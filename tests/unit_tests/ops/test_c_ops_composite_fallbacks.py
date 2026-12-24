# Copyright (c) 2026 BAAI. All rights reserved.

"""Tests for empty-build fallbacks of kernels that only ship in vllm._C."""

import torch

from vllm_fl.ops._C_ops_registry import (
    _cp_gather_cache_impl,
    _gather_and_maybe_dequant_cache_impl,
    _swigluoai_and_mul_impl,
)


def _swigluoai_reference(x: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    gate = x[..., ::2].float().clamp(max=limit)
    up = x[..., 1::2].float().clamp(min=-limit, max=limit)
    return (up + 1.0) * gate * torch.sigmoid(gate * alpha)


def test_swigluoai_and_mul_fallback_matches_reference():
    x = torch.linspace(-9.0, 9.0, 2 * 5 * 8, dtype=torch.float32).reshape(5, 16)
    out = torch.empty(5, 8, dtype=torch.bfloat16)
    _swigluoai_and_mul_impl(out, x, alpha=1.702, limit=7.0)
    expected = _swigluoai_reference(x, 1.702, 7.0).to(torch.bfloat16)
    torch.testing.assert_close(out, expected)


def test_swigluoai_and_mul_fallback_defaults():
    x = torch.randn(3, 12, dtype=torch.float32)
    out = torch.empty(3, 6, dtype=torch.float32)
    _swigluoai_and_mul_impl(out, x)
    expected = _swigluoai_reference(x, 1.702, 7.0)
    torch.testing.assert_close(out, expected)


def _expected_gather(
    src_cache, block_table, cu_seq_lens, token_to_seq, num_tokens, seq_starts=None
):
    page_size = src_cache.shape[1]
    flat = src_cache.reshape(-1, src_cache.shape[-1])
    rows = []
    for token in range(num_tokens):
        seq = int(token_to_seq[token])
        pos = token - int(cu_seq_lens[seq])
        if seq_starts is not None:
            pos += int(seq_starts[seq])
        block = int(block_table[seq, pos // page_size])
        rows.append(flat[block * page_size + pos % page_size])
    return torch.stack(rows)


def test_gather_and_maybe_dequant_cache_matches_reference():
    src_cache = torch.arange(4 * 2 * 4, dtype=torch.float32).reshape(4, 2, 1, 4)
    block_table = torch.tensor([[0, 2], [1, 3]], dtype=torch.int32)
    cu_seq_lens = torch.tensor([0, 3, 5], dtype=torch.int32)
    token_to_seq = torch.tensor([0, 0, 0, 1, 1], dtype=torch.int32)
    seq_starts = torch.tensor([1, 0], dtype=torch.int32)
    dst = torch.full((8, 1, 4), -1.0, dtype=torch.bfloat16)

    _gather_and_maybe_dequant_cache_impl(
        src_cache,
        dst,
        block_table,
        cu_seq_lens,
        token_to_seq,
        5,
        "auto",
        torch.tensor(1.0),
        seq_starts,
    )

    expected = _expected_gather(
        src_cache, block_table, cu_seq_lens, token_to_seq, 5, seq_starts
    ).to(torch.bfloat16)
    torch.testing.assert_close(dst[:5], expected.unsqueeze(1))
    # Padding rows past num_tokens stay untouched.
    assert torch.all(dst[5:] == -1.0)


def test_gather_and_maybe_dequant_cache_without_seq_starts():
    src_cache = torch.arange(3 * 4 * 2, dtype=torch.float32).reshape(3, 4, 2)
    block_table = torch.tensor([[2, 1, 0]], dtype=torch.int32)
    cu_seq_lens = torch.tensor([0, 3], dtype=torch.int32)
    token_to_seq = torch.tensor([0, 0, 0], dtype=torch.int32)
    dst = torch.empty(3, 2, dtype=torch.float32)

    _gather_and_maybe_dequant_cache_impl(
        src_cache,
        dst,
        block_table,
        cu_seq_lens,
        token_to_seq,
        3,
        "auto",
        torch.tensor(1.0),
        None,
    )

    expected = _expected_gather(
        src_cache, block_table, cu_seq_lens, token_to_seq, 3, None
    )
    torch.testing.assert_close(dst, expected)


def test_cp_gather_cache_matches_reference():
    src_cache = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
    block_table = torch.tensor([[0, 2], [1, 3]], dtype=torch.int32)
    cu_seq_lens = torch.tensor([0, 3, 5], dtype=torch.int32)
    seq_starts = torch.tensor([1, 0], dtype=torch.int32)
    dst = torch.empty(5, 3, dtype=torch.float32)

    _cp_gather_cache_impl(src_cache, dst, block_table, cu_seq_lens, 2, seq_starts)

    page_size = 2
    flat = src_cache.reshape(-1, 3)
    expected = []
    for seq, length in enumerate([3, 2]):
        for offset in range(length):
            pos = int(seq_starts[seq]) + offset
            block = int(block_table[seq, pos // page_size])
            expected.append(flat[block * page_size + pos % page_size])
    torch.testing.assert_close(dst, torch.stack(expected))
