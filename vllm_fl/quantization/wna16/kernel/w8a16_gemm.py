# Copyright (c) 2026 BAAI. All rights reserved.

"""Triton kernels for packed GPTQ W8A16 linear layers."""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _gptq_w8a16_gemm_kernel(
    x,
    words,
    scales,
    groups,
    out,
    m,
    n: tl.constexpr,
    k: tl.constexpr,
    stride_m,
    stride_k,
    group_size: tl.constexpr,
    ordered: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for tile in range(k // BLOCK_K):
        channels = tile * BLOCK_K + tl.arange(0, BLOCK_K)
        a = tl.load(
            x + rows[:, None] * stride_m + channels[None, :] * stride_k,
            rows[:, None] < m,
            other=0,
        )
        packed = tl.load(
            words + (channels[:, None] // 4) * n + cols[None, :],
            cols[None, :] < n,
            other=0,
        )
        codes = ((packed >> (8 * (channels[:, None] % 4))) & 255) - 128
        if ordered:
            group = tl.load(groups + channels)
            scale = tl.load(
                scales + group[:, None] * n + cols[None, :],
                cols[None, :] < n,
                other=0,
            )
        else:
            scale = tl.load(
                scales + (tile * BLOCK_K // group_size) * n + cols,
                cols < n,
                other=0,
            )[None, :]
        weight = (codes.to(tl.float32) * scale).to(a.dtype)
        acc += tl.dot(a, weight)
    tl.store(
        out + rows[:, None] * n + cols[None, :],
        acc,
        (rows[:, None] < m) & (cols[None, :] < n),
    )


def gptq_w8a16_gemm(
    x: torch.Tensor,
    words: torch.Tensor,
    scales: torch.Tensor,
    groups: torch.Tensor,
    out: torch.Tensor,
    *,
    group_size: int,
    ordered: bool,
) -> None:
    """Launch the packed GPTQ W8A16 GEMM."""
    m, k = x.shape
    n = out.shape[1]
    block_m, block_n, block_k = 16, 64, 32
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    _gptq_w8a16_gemm_kernel[grid](
        x,
        words,
        scales,
        groups,
        out,
        m,
        n,
        k,
        *x.stride(),
        group_size,
        ordered,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
    )


__all__ = ["gptq_w8a16_gemm"]
