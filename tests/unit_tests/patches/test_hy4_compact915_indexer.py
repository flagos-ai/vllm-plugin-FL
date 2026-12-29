# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import torch

from vllm_fl.models.hy4.compact915_indexer import (
    MAX_SCORE_BYTES,
    Compact915Indexer,
    _replace_negative_infinity,
    check_bf16_paged_scores,
    score_row_slices,
)


def test_score_slices_bound_long_prefill_and_preserve_selector_grouping():
    rows, columns, window = 961, 124192, 66560
    budget = 512 * 1024**2
    slices = list(score_row_slices(rows, columns, window, budget))

    assert [row for part in slices for row in range(part.start, part.stop)] == list(
        range(rows)
    )
    assert all(part.start % 4 == 0 for part in slices)
    assert all(
        (part.stop - part.start) * (columns + window) * 4 <= MAX_SCORE_BYTES
        for part in slices
    )


def test_window_gather_can_cross_requests_and_noncontiguous_physical_pages():
    cache = torch.zeros((4, 64, 1, 128), dtype=torch.bfloat16)
    for page in range(cache.shape[0]):
        cache[page, :, 0, 0] = page * 64 + torch.arange(64)
    metadata = SimpleNamespace(
        cu_seq_lens=torch.tensor([0, 65, 69], dtype=torch.int32),
        block_table=torch.tensor([[3, 1], [0, 0]], dtype=torch.int32),
    )

    keys = Compact915Indexer._gather_window(cache, metadata, 63, 6)

    assert keys.shape == (1, 64, 1, 128)
    assert keys[0, :6, 0, 0].tolist() == [255, 64, 0, 1, 2, 3]
    assert torch.count_nonzero(keys[:, 6:]) == 0


def test_filter_invalid_prefill_scores_with_request_relative_indices():
    logits = torch.tensor([[0.0, -torch.inf, 1.0, -torch.inf, torch.inf, float("nan")]])
    indices = torch.tensor([[0, 1, 2, 3, -1]], dtype=torch.int32)

    _replace_negative_infinity(logits, indices, starts=torch.tensor([[2]]))

    assert indices.tolist() == [[0, -1, 2, 3, -1]]


def test_decode_masks_padded_requests_in_a_larger_graph_bucket():
    indexer = Compact915Indexer.__new__(Compact915Indexer)
    torch.nn.Module.__init__(indexer)
    indexer.output = torch.empty((32, 2048), dtype=torch.int32)
    indexer.max_length = 64
    indexer.decode_masks_negative_infinity = True
    lengths = torch.ones((32,), dtype=torch.int32)
    lengths[19:] = 0
    metadata = SimpleNamespace(
        requires_padding=True,
        decode_lens=lengths,
        seq_lens=torch.full((32, 1), 21, dtype=torch.int32),
        block_table=torch.zeros((32, 1), dtype=torch.int32),
        schedule_metadata=None,
    )

    def scores(q, cache, weights, context_lens, table, _, maximum, *, clean_logits):
        assert q.shape[:2] == (32, 1)
        assert context_lens[:, 0].tolist() == [21] * 19 + [0] * 13
        assert clean_logits
        return torch.zeros((32, maximum))

    def topk(scores, step, lengths, output, *args, mask_negative_infinity=False):
        assert step == 1 and mask_negative_infinity
        output.copy_(torch.where(lengths[:, None] > 0, 0, -1))

    indexer.paged_scores = scores
    indexer.decode_topk = topk
    indexer._decode(None, metadata, 32, torch.zeros((32, 32, 128)), torch.zeros(32, 32))

    assert torch.all(indexer.output[:19] == 0)
    assert torch.all(indexer.output[19:] == -1)


def test_provider_self_check_accepts_paged_reference_and_rejects_wrong_scores():
    def scorer(query, cache, weights, lengths, table, _, maximum, *, clean_logits):
        assert weights.dtype == torch.float32
        out = torch.full((query.shape[0], maximum), -torch.inf, dtype=torch.float32)
        for row, length in enumerate(lengths.flatten().tolist()):
            if length:
                keys = cache[table[row]].reshape(-1, query.shape[-1])[:length].float()
                scores = (query[row, 0].float() @ keys.T).relu()
                out[row, :length] = (scores * weights[row, :, None]).sum(0)
        return out

    def incorrect_scorer(*args, **kwargs):
        out = scorer(*args, **kwargs)
        out[0, 80] += 1.0
        return out

    device = torch.device("cpu")
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        check_bf16_paged_scores(scorer, device)
    finally:
        torch.set_default_dtype(previous)
    try:
        check_bf16_paged_scores(incorrect_scorer, device)
    except RuntimeError as error:
        assert "failed the startup numerical check" in str(error)
    else:
        raise AssertionError("A numerically incorrect provider was accepted")


def test_prefill_uses_provider_mask_only_when_supported():
    from unittest.mock import Mock, patch

    from vllm_fl.models.hy4 import compact915_indexer as module

    op = Compact915Indexer.__new__(Compact915Indexer)
    torch.nn.Module.__init__(op)
    op.output = torch.empty((2, 2048), dtype=torch.int32)
    op.max_length = op.max_gather = 64
    op.budget = MAX_SCORE_BYTES
    op._gather_window = Mock(return_value=None)
    scores = torch.zeros((2, 64))
    op._score_window = Mock(return_value=scores)
    starts = torch.tensor([3, 11], dtype=torch.int32)
    chunk = SimpleNamespace(
        token_start=0,
        token_end=2,
        total_seq_lens=64,
        cu_seqlen_ks=starts,
        cu_seqlen_ke=starts + 15,
    )
    for supported in (False, True):
        op.prefill_masks_negative_infinity = supported
        op.prefill_topk = Mock()
        with patch.object(module, "_replace_negative_infinity") as post:
            op._prefill(None, SimpleNamespace(chunks=[chunk]), scores, scores)
        assert op.prefill_topk.call_count == 1
        if supported:
            assert op.prefill_topk.call_args.kwargs == {"mask_negative_infinity": True}
            post.assert_not_called()
        else:
            assert not op.prefill_topk.call_args.kwargs
            assert post.call_count == 1
            assert torch.equal(post.call_args.args[2], starts[:, None])


def test_selected_score_fallback_on_device():
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("requires C550 runtime")
    from vllm_fl.models.hy4.c550.scores import mask_selected

    scores = torch.zeros((3, 130), device="cuda")[:, ::2]
    scores[:, 7] = -torch.inf
    scores[:, 8] = torch.inf
    scores[:, 9] = torch.nan
    for starts in (None, torch.tensor([3, 7, 0], device="cuda", dtype=torch.int32)):
        ids = torch.full((3, 2048), -1, device="cuda", dtype=torch.int32)
        ids[:2, :9] = torch.tensor([0, 1, 2, 4, 5, 6, 7, 7, 65], device="cuda")
        ref = ids.cpu()
        _replace_negative_infinity(
            scores.cpu(), ref, 0 if starts is None else starts.cpu()[:, None]
        )
        mask_selected(scores, ids, starts)
        assert torch.equal(ids.cpu(), ref)
