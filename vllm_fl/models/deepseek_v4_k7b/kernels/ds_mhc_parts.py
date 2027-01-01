# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""C550 mHC. Compare each 24-column FP32 partial AND each partial sum of squares."""

import torch
import triton
import triton.language as tl


@triton.jit
def dsv4_prenorm_partials(
    X,
    F,
    P,
    S,
    M,
    K: tl.constexpr,
    PARTS: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    MODE: tl.constexpr,
):
    tl.static_assert(K % PARTS == 0)
    D: tl.constexpr = K // PARTS
    tl.static_assert(D % BK == 0)
    g = tl.program_id(1)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.arange(0, 32)
    dk = g * D + tl.arange(0, BK)
    proj = tl.zeros((BM, 32), dtype=tl.float32)
    squares = tl.zeros((BM, BK), dtype=tl.float32)
    for i in range(D // BK):
        offs = dk + i * BK
        x = tl.load(X + m[:, None] * K + offs[None, :], m[:, None] < M, 0)
        w = tl.load(F + n[:, None] * K + offs[None, :], n[:, None] < 24, 0.0)
        v = x.to(tl.float32)
        squares += v * v
        if MODE == 0:
            proj = tl.dot(v, tl.trans(w), proj, input_precision="ieee")
        else:
            # Keep the remaining weight bits as a second BF16 product.
            high = w.to(tl.bfloat16)
            low = (w - high.to(tl.float32)).to(tl.bfloat16)
            proj = tl.dot(x, tl.trans(high), proj)
            proj = tl.dot(x, tl.trans(low), proj)
    r = g * M + m
    tl.store(
        P + r[:, None] * 24 + n[None, :], proj, (m[:, None] < M) & (n[None, :] < 24)
    )
    tl.store(S + r, tl.sum(squares, 1), m < M)


def _run_g(x, w, p, s, splits, mode, bm, bk, warps):
    m, k = x.shape
    assert (k, splits) in ((7168, 16), (28672, 64), (28672, 16))
    assert w.shape == (24, k) and p.shape == (splits, m, 24) and s.shape == (splits, m)
    assert x.dtype == torch.bfloat16 and all(
        t.dtype == torch.float32 for t in (w, p, s)
    )
    assert all(
        t.device == x.device and t.is_cuda and t.is_contiguous() for t in (x, w, p, s)
    )
    dsv4_prenorm_partials[(triton.cdiv(m, bm), splits)](
        x, w, p, s, m, k, splits, bm, bk, mode, num_warps=warps, num_stages=2
    )


# Single-launch mHC projection and squared norm with FP32 operands.


@triton.jit
def dsv4_prenorm_exact(
    X,
    F,
    P,
    S,
    M,
    K: tl.constexpr,
    PARTS: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    PAIR: tl.constexpr,
    TRANS: tl.constexpr,
    EXACT: tl.constexpr,
):
    D: tl.constexpr = K // PARTS
    tl.static_assert(K % PARTS == 0 and D % BK == 0)
    g = tl.program_id(1)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    row = m
    if not EXACT:
        row = tl.where(m < M, m, 0)
    n = tl.arange(0, 32)
    col = tl.where(n < 24, n, 0)
    dk = g * D + tl.arange(0, BK)
    if TRANS:
        proj = tl.zeros((32, BM), dtype=tl.float32)
    else:
        proj = tl.zeros((BM, 32), dtype=tl.float32)
    squares = tl.zeros((BM, BK), dtype=tl.float32)
    for i in range(D // BK):
        offs = dk + i * BK
        x = tl.load(X + row[:, None] * K + offs[None, :])
        weight = tl.load(F + col[:, None] * K + offs[None, :])
        v = x.to(tl.float32)
        squares += v * v
        w = weight
        if TRANS:
            proj = tl.dot(w, tl.trans(v), proj, input_precision="ieee")
        else:
            proj = tl.dot(v, tl.trans(w), proj, input_precision="ieee")
    # Keep the Triton constexpr selection separate from the tensor value.
    if TRANS:  # noqa: SIM108
        result = tl.trans(proj)
    else:
        result = proj
    r = g * M + m
    tl.store(
        P + r[:, None] * 24 + n[None, :], result, (m[:, None] < M) & (n[None, :] < 24)
    )
    tl.store(S + r, tl.sum(squares, 1), m < M)


def optimized(x, w, p, s, splits, config):
    m, k = x.shape
    bm, bk, warps, stages, pair, trans = config
    assert pair == 0
    assert k in (7168, 28672) and splits == (16 if k == 7168 or m >= 512 else 64)
    assert x.dtype == torch.bfloat16 and w.shape == (24, k)
    assert p.shape == (splits, m, 24) and s.shape == (splits, m)
    assert (
        x.is_cuda
        and x.is_contiguous()
        and all(
            t.device == x.device and t.dtype == torch.float32 and t.is_contiguous()
            for t in (w, p, s)
        )
    )
    dsv4_prenorm_exact[(triton.cdiv(m, bm), splits)](
        x,
        w,
        p,
        s,
        m,
        k,
        splits,
        bm,
        bk,
        pair,
        trans,
        m % bm == 0,
        num_warps=warps,
        num_stages=stages,
    )


_TILES = {
    (16, 7168, 16): (32, 64, 4, 2, 0, 1),
    (272, 28672, 64): (32, 64, 2, 1, 0, 0),
    (512, 28672, 16): (32, 64, 4, 2, 0, 1),
    (528, 28672, 16): (64, 64, 4, 2, 0, 1),
    (1024, 7168, 16): (64, 64, 4, 1, 0, 0),
}


def run(x, w, p, s, splits, mode, bm, bk, warps):
    tile = _TILES.get((x.shape[0], x.shape[1], splits)) if mode == 0 else None
    if tile is not None:
        return optimized(x, w, p, s, splits, tile)
    return _run_g(x, w, p, s, splits, mode, bm, bk, warps)
