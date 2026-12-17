# Copyright (c) 2026 BAAI. All rights reserved.

from types import SimpleNamespace

import pytest
import torch


def test_attention_backend_selection(monkeypatch):
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_fl.dispatch.backends.flaggems import register_ops
    from vllm_fl.dispatch.registry import OpRegistry

    monkeypatch.setattr(register_ops, "use_flaggems_op", lambda op: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    registry = OpRegistry()
    register_ops.register_builtins(registry)
    select = registry.get_implementation("attention_backend", "default.flagos").fn
    monkeypatch.delenv("VLLM_FL_USE_FLAGGEMS_ATTN", raising=False)
    assert select() == AttentionBackendEnum.TRITON_ATTN.get_path()
    monkeypatch.setenv("VLLM_FL_USE_FLAGGEMS_ATTN", "1")
    with pytest.raises(NotImplementedError):
        select(use_mla=True)
    assert (
        select()
        == "vllm_fl.dispatch.backends.flaggems.impl.attention.AttentionFLBackend"
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
@pytest.mark.parametrize("page,heads,kv_heads", [(16, 12, 2), (32, 8, 1)])
@pytest.mark.parametrize(
    "lengths",
    [(3, 13), (1, 1), (1, 5)],
    ids=["prefill", "decode", "mixed"],
)
def test_paged_attention(page, heads, kv_heads, lengths):
    """Read interleaved physical pages after a separate KV update."""
    pytest.importorskip("flag_gems")
    from vllm_fl.dispatch.backends.flaggems.impl.attention import (
        AttentionFLBackend,
        AttentionFLMetadata,
    )

    assert AttentionFLBackend.forward_includes_kv_cache_update is False
    dim = 256
    impl = AttentionFLBackend.get_impl_cls()(
        heads, dim, dim**-0.5, kv_heads, None, None, "auto"
    )
    scale = torch.ones(1, device="cuda")
    layer = SimpleNamespace(_q_scale=scale, _k_scale=scale, _v_scale=scale)
    table = [[3, 1], [0, 2]]
    tokens = sum(lengths)
    starts = [0, lengths[0], tokens]
    slots = [
        row[1] * page + offset
        for row, length in zip(table, lengths)
        for offset in range(length)
    ]
    metadata = AttentionFLMetadata(
        num_actual_tokens=tokens,
        max_query_len=max(lengths),
        query_start_loc=torch.tensor(starts, device="cuda", dtype=torch.int32),
        max_seq_len=page + max(lengths),
        seq_lens=torch.tensor(lengths, device="cuda", dtype=torch.int32) + page,
        block_table=torch.tensor(table, device="cuda", dtype=torch.int32),
        slot_mapping=torch.tensor(slots, device="cuda", dtype=torch.int64),
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
    )
    options = dict(
        device="cuda",
        dtype=torch.bfloat16,
        generator=torch.Generator(device="cuda").manual_seed(42),
    )
    cache = torch.randn(4, 2, page, kv_heads, dim, **options).transpose(0, 1)
    query = torch.randn(tokens, heads, dim, **options)
    key, value = torch.randn(2, tokens, kv_heads, dim, **options).unbind()
    expected_cache = cache.clone()
    for i, length in enumerate(lengths):
        rows = slice(starts[i], starts[i + 1])
        expected_cache[0, table[i][1], :length] = key[rows]
        expected_cache[1, table[i][1], :length] = value[rows]

    impl.do_kv_cache_update(layer, key, value, cache, metadata.slot_mapping)
    torch.testing.assert_close(cache, expected_cache, atol=0, rtol=0)
    out = torch.empty_like(query)
    impl.forward(layer, query, key, value, cache, metadata, output=out)
    for i, length in enumerate(lengths):
        rows = slice(starts[i], starts[i + 1])
        kv = expected_cache[:, table[i]].flatten(1, 2)[:, : page + length]
        k, v = kv.repeat_interleave(heads // kv_heads, dim=2).transpose(1, 2).float()
        scores = query[rows].float().transpose(0, 1) @ k.transpose(1, 2) * impl.scale
        mask = torch.ones(length, page + length, device="cuda", dtype=torch.bool).tril(
            page
        )
        expected = scores.masked_fill(~mask, -torch.inf).softmax(-1) @ v
        torch.testing.assert_close(
            out[rows].float(), expected.transpose(0, 1), atol=0.02, rtol=0.02
        )
