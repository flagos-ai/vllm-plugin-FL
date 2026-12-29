# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Eager DSpark DP padding must expose no stale query or cache-address rows."""

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import SlidingWindowMLASpec

from vllm_fl.models.deepseek_v41.cache import DeepseekV41CacheMetadataBuilder

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="device metadata kernels"),
]


def test_real_query_metadata_pads_and_clears_previous_batch():
    device = torch.device("cuda")
    spec = SlidingWindowMLASpec(
        block_size=64,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        sliding_window=128,
    )
    owner = SimpleNamespace(
        kind="swa", kv_cache=torch.empty((5, 64, 584), dtype=torch.uint8, device=device)
    )
    cfg = SimpleNamespace(
        attention_config=SimpleNamespace(use_non_causal=True),
        compilation_config=SimpleNamespace(static_forward_context={"draft": owner}),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=40),
        model_config=SimpleNamespace(max_model_len=256),
    )
    builder = DeepseekV41CacheMetadataBuilder(spec, ["draft"], cfg, device)

    def build(requests, end):
        n = requests * 5
        query = torch.arange(requests + 1, dtype=torch.int32) * 5
        common = CommonAttentionMetadata(
            query_start_loc=query.to(device),
            query_start_loc_cpu=query,
            seq_lens=torch.full((requests,), end, dtype=torch.int32, device=device),
            num_reqs=requests,
            num_actual_tokens=n,
            max_query_len=5,
            max_seq_len=256,
            block_table_tensor=torch.tensor(
                [[1, 2, 3, 4]] * requests, dtype=torch.int32, device=device
            ),
            slot_mapping=torch.ones(n, dtype=torch.int64, device=device),
            causal=False,
            positions=torch.arange(
                end - 5, end, dtype=torch.int64, device=device
            ).repeat(requests),
        )
        return builder.build(0, common)

    build(4, 205)
    actual = build(1, 165).for_num_tokens(40)
    logical = torch.arange(32, 165)
    expected = (logical // 64 + 1) * 64 + logical % 64
    torch.testing.assert_close(
        actual.swa_indices[:5, 0, :133].cpu(),
        expected.to(torch.int32).expand(5, -1),
        rtol=0,
        atol=0,
    )
    assert (actual.swa_indices[:, 0, 133:] == -1).all()
    assert (actual.swa_indices[5:] == -1).all()
    assert (actual.slot_mapping[5:] == -1).all()
    assert (actual.token_to_req[5:] == -1).all()
    assert (actual.context_lens[5:] == 0).all()
    with pytest.raises(ValueError, match="capacity"):
        actual.for_num_tokens(41)


def test_causal_205_rows_after_full_batch(monkeypatch):
    from vllm_fl.models.deepseek_v41 import cache

    monkeypatch.setattr(cache, "USE_C550_DP8_1K_TUNING", True)
    device = torch.device("cuda")
    spec = SlidingWindowMLASpec(
        block_size=64,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        sliding_window=128,
    )
    owner = SimpleNamespace(
        kind="swa", kv_cache=torch.empty((5, 64, 584), dtype=torch.uint8, device=device)
    )
    cfg = SimpleNamespace(
        attention_config=SimpleNamespace(use_non_causal=False),
        compilation_config=SimpleNamespace(static_forward_context={"target": owner}),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=256),
        model_config=SimpleNamespace(max_model_len=256),
    )
    builder = DeepseekV41CacheMetadataBuilder(spec, ["target"], cfg, device)

    def build(n):
        q = torch.tensor([0, n], dtype=torch.int32)
        c = CommonAttentionMetadata(
            query_start_loc=q.to(device),
            query_start_loc_cpu=q,
            seq_lens=torch.tensor([n], dtype=torch.int32, device=device),
            num_reqs=1,
            num_actual_tokens=n,
            max_query_len=n,
            max_seq_len=256,
            block_table_tensor=torch.tensor(
                [[1, 2, 3, 4]], dtype=torch.int32, device=device
            ),
            slot_mapping=torch.ones(n, dtype=torch.int64, device=device),
            causal=True,
            positions=torch.arange(n, dtype=torch.int64, device=device),
        )
        return builder.build(0, c)

    full = build(256)
    assert full.prefill_spans == ((0, 0, 256),)
    expected_lengths = torch.arange(1, 257, dtype=torch.int32).clamp(max=128)
    torch.testing.assert_close(full.scan_lengths.cpu(), expected_lengths)
    torch.testing.assert_close(
        full.context_lens.cpu(), torch.arange(1, 257, dtype=torch.int32)
    )
    actual = build(205).for_num_tokens(256)
    torch.testing.assert_close(
        actual.slot_mapping[:205].cpu(),
        torch.arange(64, 269, dtype=torch.int64),
        rtol=0,
        atol=0,
    )
    assert (actual.token_to_req[:205] == 0).all()
    assert actual.scan_lengths is None
    assert actual.prefill_spans is None
    assert (actual.slot_mapping[205:] == -1).all()
    assert (actual.token_to_req[205:] == -1).all()
    assert (actual.swa_indices[205:] == -1).all()
    assert (actual.context_lens[205:] == 0).all()


def test_mixed_long_prefill_spans_use_batch_request_indices(monkeypatch):
    from vllm_fl.models.deepseek_v41 import cache

    monkeypatch.setattr(cache, "USE_C550_DP8_1K_TUNING", True)
    device = torch.device("cuda")
    spec = SlidingWindowMLASpec(
        block_size=64,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        sliding_window=128,
    )
    owner = SimpleNamespace(
        kind="swa",
        kv_cache=torch.empty((600, 64, 584), dtype=torch.uint8, device=device),
    )
    cfg = SimpleNamespace(
        attention_config=SimpleNamespace(use_non_causal=False),
        compilation_config=SimpleNamespace(static_forward_context={"target": owner}),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
        model_config=SimpleNamespace(max_model_len=32768),
    )
    builder = DeepseekV41CacheMetadataBuilder(spec, ["target"], cfg, device)
    # AV redistributes the small verification requests on GPU. CPU keeps an
    # even split; the following non-draft prefill starts after the same total.
    query = torch.tensor([0, 3, 6, 1030], dtype=torch.int32)
    gpu_query = torch.tensor([0, 1, 6, 1030], dtype=torch.int32, device=device)
    lengths = torch.tensor([16385, 16389, 4096], dtype=torch.int32, device=device)
    common = CommonAttentionMetadata(
        query_start_loc=gpu_query,
        query_start_loc_cpu=query,
        seq_lens=lengths,
        num_reqs=3,
        num_actual_tokens=1030,
        max_query_len=1024,
        max_seq_len=16387,
        block_table_tensor=torch.arange(512, dtype=torch.int32, device=device).repeat(
            3, 1
        ),
        slot_mapping=torch.ones(1030, dtype=torch.int64, device=device),
        causal=True,
        positions=torch.cat(
            (
                torch.arange(16384, 16385, device=device),
                torch.arange(16384, 16389, device=device),
                torch.arange(3072, 4096, device=device),
            )
        ),
    )
    result = builder.build(0, common)
    assert result.prefill_spans == ((2, 6, 1030),)
    assert result.request_lens is lengths
    assert (result.token_to_req[:1] == 0).all()
    assert (result.token_to_req[1:6] == 1).all()
    assert (result.token_to_req[6:] == 2).all()
    # A padded eager batch must not expose hints for a different tensor extent.
    assert result.for_num_tokens(2048).prefill_spans is None


@pytest.mark.parametrize("ratio", [1, 2])
def test_index_table_prefix_keeps_full_slot_domain_and_graph_updates(ratio):
    from vllm_fl.models.deepseek_v41.attention_metadata import prepare_cache_metadata

    device = "cuda"
    positions = torch.tensor([0, 70, 640, 767, 769], device=device, dtype=torch.int64)
    query = torch.tensor([0, 5], device=device, dtype=torch.int32)
    lengths = torch.tensor([770], device=device, dtype=torch.int32)
    requests = torch.zeros(5, device=device, dtype=torch.int32)
    table = torch.arange(3, 15, device=device, dtype=torch.int32).view(1, 12)
    original = torch.ones(5, device=device, dtype=torch.int64)
    slots = torch.empty_like(original)
    groups = torch.empty_like(original)
    contexts = torch.empty(5, device=device, dtype=torch.int32)
    backing = torch.full((5, 9), 123456, device=device, dtype=torch.int32)
    prefix = backing[:, :3]

    def launch():
        prepare_cache_metadata(
            positions,
            query,
            lengths,
            requests,
            table,
            original,
            5,
            1,
            32,
            ratio,
            64,
            slots,
            groups,
            contexts,
            token_tables_out=prefix,
        )

    def check():
        pos = positions.cpu().tolist()
        pages = table.cpu()[0].tolist()
        expected_slots, expected_groups, expected_contexts, expected_tables = (
            [],
            [],
            [],
            [],
        )
        for p in pos:
            valid = 0 <= p < len(pages) * 64
            expected_slots.append(
                pages[p // 64] * (64 // ratio) + p % 64 // ratio
                if valid and (p + 1) % ratio == 0
                else -1
            )
            expected_groups.append(p // ratio * ratio if valid else 0)
            expected_contexts.append((p + 1) // ratio if valid else 0)
            expected_tables.append(pages[:3] if valid else [-1] * 3)
        for actual, expected in (
            (slots, expected_slots),
            (groups, expected_groups),
            (contexts, expected_contexts),
            (prefix, expected_tables),
        ):
            torch.testing.assert_close(
                actual.cpu(), torch.tensor(expected, dtype=actual.dtype), rtol=0, atol=0
            )
        assert (backing[:, 3:] == 123456).all()

    launch()
    check()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    positions.copy_(torch.tensor([127, 768, 3, 766, 640], device=device))
    table.add_(1)
    graph.replay()
    torch.cuda.synchronize()
    check()
