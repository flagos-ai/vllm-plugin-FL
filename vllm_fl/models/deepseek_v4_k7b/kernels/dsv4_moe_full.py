# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Guarded C550 TP8 W13/W2. Separate 1024-row down-projection and masked tails."""

import torch
import triton
import triton.language as tl


@triton.jit
def _w2_tile(
    A,
    B,
    C,
    SA,
    SB,
    ROUTER,
    PERM,
    e,
    first,
    col_tile,
    ROWS: tl.constexpr,
    NR: tl.constexpr,
    BN: tl.constexpr,
    UNROLL: tl.constexpr,
):
    ids = tl.load(PERM + first + tl.arange(0, ROWS))
    valid = (ids >= 0) & (ids < NR)
    row = tl.where(valid, ids, 0)
    col = col_tile * BN + tl.arange(0, BN)
    ks = tl.arange(0, 128)
    ap = A + row[:, None] * 384 + ks[None, :]
    bp = B + (e * 7168 + col[:, None]) * 384 + ks[None, :]
    acc = tl.zeros((ROWS, BN), dtype=tl.int32)
    if UNROLL:
        for i in tl.static_range(3):
            a = tl.load(ap + i * 128)
            b = tl.load(bp + i * 128)
            acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
    else:
        for i in range(3):
            a = tl.load(ap + i * 128)
            b = tl.load(bp + i * 128)
            acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
    scale = tl.load(SA + row) * tl.load(ROUTER + row)
    sb = tl.load(SB + e * 7168 + col)
    out = acc.to(tl.float32) * (scale[:, None] * sb[None, :])
    tl.store(
        C + row[:, None] * 7168 + col[None, :], out.to(tl.bfloat16), valid[:, None]
    )


@triton.jit
def dsv4_w2_candidate(
    A,
    B,
    C,
    SA,
    SB,
    ROUTER,
    PERM,
    EXPERT,
    POST,
    NR: tl.constexpr,
    CAP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    UNROLL: tl.constexpr,
    GROUPS: tl.constexpr,
    MERGE: tl.constexpr,
):
    tl.static_assert(7168 % BN == 0)
    tl.static_assert(384 * 7168 * 384 < 2147483647)
    pid = tl.program_id(0)
    nc = 7168 // BN
    g = pid // (nc * GROUPS) * GROUPS + pid % GROUPS
    nt = pid // GROUPS % nc
    used = tl.load(POST)
    # POST counts complete padded blocks. CAP is a row upper bound and need
    # not be a multiple of BM. No loads from the final partial capacity.
    if ((g + 1) * BM > used) | ((g + 1) * BM > CAP):
        return
    e = tl.load(EXPERT + g)
    if (e < 0) | (e >= 384):
        return
    if MERGE:
        # Pair (0,1), (2,3), ... only when both blocks use the same B.
        # The even block handles both rows. The odd partner emits no stores.
        neighbor = g ^ 1
        paired = ((neighbor + 1) * BM <= used) & ((neighbor + 1) * BM <= CAP)
        other = tl.load(EXPERT + neighbor, mask=paired, other=-1)
        if e == other:
            if g % 2 == 0:
                _w2_tile(
                    A, B, C, SA, SB, ROUTER, PERM, e, g * BM, nt, BM * 2, NR, BN, UNROLL
                )
        else:
            _w2_tile(A, B, C, SA, SB, ROUTER, PERM, e, g * BM, nt, BM, NR, BN, UNROLL)
    else:
        _w2_tile(A, B, C, SA, SB, ROUTER, PERM, e, g * BM, nt, BM, NR, BN, UNROLL)


_SHAPES = (
    (6144, 384),
    (384, 7168, 384),
    (1024, 6, 7168),
    (6144, 1),
    (384, 7168, 1),
    (1024, 6),
    (18048,),
    (564,),
    (1,),
)
_DTYPES = (
    torch.int8,
    torch.int8,
    torch.bfloat16,
    torch.float32,
    torch.float32,
    torch.float32,
    torch.int32,
    torch.int32,
    torch.int32,
)


def try_stage2(
    a,
    b,
    c,
    sa,
    sb,
    bias,
    router,
    perm,
    expert,
    post,
    em,
    top_k,
    weighted,
    *,
    tile_m,
    has_expert_map,
):
    if (
        em != 18048
        or top_k != 1
        or not weighted
        or bias is not None
        or tile_m != 32
        or has_expert_map
    ):
        return False
    tensors = (a, b, c, sa, sb, router, perm, expert, post)
    if a is None or not a.is_cuda or torch.cuda.current_device() != a.device.index:
        return False
    if any(
        t is None
        or t.device != a.device
        or t.shape != shape
        or t.dtype != dtype
        or not t.is_contiguous()
        for t, shape, dtype in zip(tensors, _SHAPES, _DTYPES)
    ):
        return False
    dsv4_w2_candidate[(564 * 56,)](
        *tensors, 6144, 18048, 32, 128, 1, 1, 1, num_warps=4, num_stages=1
    )
    return True


@triton.jit
def _w13_tile(
    A,
    W,
    C,
    SA,
    SW,
    PERM,
    e,
    start,
    nt,
    ROWS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    ids = tl.load(PERM + start + tl.arange(0, ROWS))
    valid = (ids >= 0) & (ids < 6144)
    row = tl.where(valid, ids, 0)
    act = row // 6
    cols = nt * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    ap = A + act[:, None] * 7168 + ks[None, :]
    wp = W + (e * 768 + cols[:, None]) * 7168 + ks[None, :]
    acc = tl.zeros((ROWS, BN), dtype=tl.int32)
    for k in range(7168 // BK):
        a = tl.load(ap + k * BK)
        w = tl.load(wp + k * BK)
        acc = tl.dot(a, tl.trans(w), acc, out_dtype=tl.int32)
    sa = tl.load(SA + act)
    sw = tl.load(SW + e * 768 + cols)
    out = acc.to(tl.float32) * (sa[:, None] * sw[None, :])
    tl.store(
        C + row[:, None] * 768 + cols[None, :], out.to(tl.bfloat16), valid[:, None]
    )


@triton.jit
def dsv4_w13_grouped(
    A,
    W,
    C,
    SA,
    SW,
    PERM,
    EXPERT,
    POST,
    GROUP: tl.constexpr,
    BN: tl.constexpr,
    BK2: tl.constexpr,
    BK1: tl.constexpr,
    PAIR: tl.constexpr,
):
    tl.static_assert(7168 % BK2 == 0 and 7168 % BK1 == 0)
    tl.static_assert(768 % BN == 0 and 564 % GROUP == 0)
    tl.static_assert(384 * 768 * 7168 < 2147483647)
    pid = tl.program_id(0)
    nc = 768 // BN
    g = pid // (nc * GROUP) * GROUP + pid % GROUP
    nt = (pid // GROUP) % nc
    used = tl.minimum(tl.load(POST), 18048)
    if (g + 1) * 32 > used:
        return
    e = tl.load(EXPERT + g)
    if (e < 0) | (e >= 384):
        return
    prev = tl.load(EXPERT + g - 1, mask=g >= 1, other=-1) == e
    prev2 = tl.load(EXPERT + g - 2, mask=g >= 2, other=-1) == e
    prev3 = tl.load(EXPERT + g - 3, mask=g >= 3, other=-1) == e
    same_next = tl.load(EXPERT + g + 1, mask=(g + 2) * 32 <= used, other=-1) == e
    # The first two blocks of each run form one CTA, regardless of parity.
    skip = prev & ((prev2 == 0) | ((g % 2 == 1) & prev3))
    merge = same_next & ((prev == 0) | ((g % 2 == 0) & prev2))
    if PAIR == 1:
        # Never read POST on host. Concentrated and dispersed routes can
        # favor smaller M tiles even if a few blocks can be merged.
        enable = (used > 6144) & (used < 11200)
        skip = skip & enable
        merge = merge & enable
    if PAIR == 2:
        # Pair only the two leading blocks of each expert.
        skip = prev & (prev2 == 0)
        merge = same_next & (prev == 0)
    if skip:
        return
    if merge:
        _w13_tile(A, W, C, SA, SW, PERM, e, g * 32, nt, 64, BN, BK2)
    else:
        _w13_tile(A, W, C, SA, SW, PERM, e, g * 32, nt, 32, BN, BK1)


@triton.jit
def dsv4_decode_i8(
    A,
    B,
    C,
    SA,
    SB,
    ROUTER,
    PERM,
    EXPERT,
    POST,
    N: tl.constexpr,
    K: tl.constexpr,
    TOP: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MODE: tl.constexpr,
    PANELS: tl.constexpr,
    SKEW: tl.constexpr,
):
    # Same int32 offsets as K3. The T16 cap is exactly 96 full 16-row blocks.
    tl.static_assert(384 * N * K < 2147483647)
    tl.static_assert(N % (BN * PANELS) == 0)
    tl.static_assert(K % BK == 0)
    pid = tl.program_id(0)
    group = pid // (N // (BN * PANELS))
    tile = pid % (N // (BN * PANELS))
    if SKEW != 0:
        # Change starting channel across experts without changing any dot product.
        tile = (tile + SKEW * group) % (N // (BN * PANELS))
    e = tl.load(EXPERT + group)
    if (e < 0) | (e >= 384) | (group * 16 >= tl.load(POST)):
        return
    lane = tl.arange(0, 16)
    ids = tl.load(PERM + group * 16 + lane)
    valid = (ids >= 0) & (ids < 96)
    row = tl.where(valid, ids, 0)
    ar = row // TOP
    if MODE == 1:
        # Replicate the first live activation in padding instead of adding token zero.
        first = tl.load(PERM + group * 16)
        ar = tl.where(valid, ar, tl.where((first >= 0) & (first < 96), first // TOP, 0))
    if MODE == 3:
        # W13 TopK is normally unique per token. Form the inverse permutation in
        # registers so the A tile can be read contiguously. Duplicates use gather.
        tl.static_assert(TOP == 6)
        inverse = tl.max(
            tl.where(valid[None, :] & (lane[:, None] == ar[None, :]), ids[None, :], -1),
            1,
        )
        unique = tl.sum((inverse >= 0).to(tl.int32), 0) == tl.sum(valid.to(tl.int32), 0)
        ids = tl.where(unique, inverse, ids)
        valid = (ids >= 0) & (ids < 96)
        row = tl.where(valid, ids, 0)
        ar = tl.where(unique, lane, ar)
    ks = tl.arange(0, BK)
    ap = A + ar[:, None] * K + ks[None, :]
    sa = tl.load(SA + ar)
    if TOP == 1:
        sa = sa * tl.load(ROUTER + row)
    if PANELS > 1:
        # The entire W2 K axis is 3 x 128. Share A and all route metadata
        # between neighboring channel panels in the same program.
        tl.static_assert(K == 384)
        tl.static_assert(BK == 128)
        a0 = tl.load(ap)
        a1 = tl.load(ap + 128)
        a2 = tl.load(ap + 256)
    for j in tl.static_range(PANELS):
        cols = (tile * PANELS + j) * BN + tl.arange(0, BN)
        bp = B + (e * N + cols[:, None]) * K + ks[None, :]
        acc = tl.zeros((16, BN), dtype=tl.int32)
        if PANELS > 1:
            acc = tl.dot(a0, tl.trans(tl.load(bp)), acc, out_dtype=tl.int32)
            acc = tl.dot(a1, tl.trans(tl.load(bp + 128)), acc, out_dtype=tl.int32)
            acc = tl.dot(a2, tl.trans(tl.load(bp + 256)), acc, out_dtype=tl.int32)
        else:
            for k in range(K // BK):
                if MODE == 2:
                    a = tl.load(ap + k * BK, mask=valid[:, None], other=0)
                else:
                    a = tl.load(ap + k * BK)
                b = tl.load(bp + k * BK)
                acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
        sb = tl.load(SB + e * N + cols)
        out = acc.to(tl.float32) * (sa[:, None] * sb[None, :])
        tl.store(
            C + row[:, None] * N + cols[None, :], out.to(tl.bfloat16), valid[:, None]
        )


@triton.jit
def dsv4_moe_routed_i8(
    A,
    B,
    C,
    SA,
    SB,
    ROUTER,
    PERM,
    EXPERT,
    POST,
    ROUTES,
    CAP,
    N: tl.constexpr,
    K: tl.constexpr,
    TOP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tl.static_assert(K % BK == 0)
    tl.static_assert(N % BN == 0)
    tl.static_assert(384 * N * K < 2147483647)
    pid = tl.program_id(0)
    group = pid // (N // BN)
    start = group * BM
    if start >= tl.load(POST):
        return
    # POST counts padded rows in full blocks, CAP can end before the next one.
    pos = start + tl.arange(0, BM)
    ids = tl.load(PERM + pos, mask=pos < CAP, other=-1)
    valid = (ids >= 0) & (ids < ROUTES)
    row = tl.where(valid, ids, 0)
    ar = row // TOP
    cols = (pid % (N // BN)) * BN + tl.arange(0, BN)
    e = tl.load(EXPERT + group)
    if (e < 0) | (e >= 384):
        return
    ks = tl.arange(0, BK)
    ap = A + ar[:, None] * K + ks[None, :]
    bp = B + (e * N + cols[:, None]) * K + ks[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k in range(K // BK):
        a = tl.load(ap + k * BK)
        b = tl.load(bp + k * BK)
        acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.int32)
    sa = tl.load(SA + ar)
    sb = tl.load(SB + e * N + cols)
    if TOP == 1:
        sa = sa * tl.load(ROUTER + row)
    out = acc.to(tl.float32) * (sa[:, None] * sb[None, :])
    tl.store(C + row[:, None] * N + cols[None, :], out.to(tl.bfloat16), valid[:, None])


def try_moe(
    a,
    b,
    c,
    sa,
    sb,
    bias,
    router,
    perm,
    expert,
    post,
    em,
    top_k,
    weighted,
    *,
    tile_m,
    has_expert_map,
):
    if (
        top_k not in (1, 6)
        or weighted != (top_k == 1)
        or bias is not None
        or tile_m not in (16, 32)
        or has_expert_map
        or c is None
        or c.ndim != 3
    ):
        return False
    t = c.shape[0]
    if t == 1024 and top_k == 1 and tile_m == 32:
        return try_stage2(
            a,
            b,
            c,
            sa,
            sb,
            bias,
            router,
            perm,
            expert,
            post,
            em,
            top_k,
            weighted,
            tile_m=tile_m,
            has_expert_map=has_expert_map,
        )
    if (
        not 1 <= t <= 1024
        or a is None
        or not a.is_cuda
        or a.device.index != torch.cuda.current_device()
    ):
        return False
    routes = 6 * t
    cap = min(routes * tile_m, routes + 384 * (tile_m - 1))
    if cap != em:
        return False
    groups = (cap + tile_m - 1) // tile_m
    n, k = (768, 7168) if top_k == 6 else (7168, 384)
    m = routes // top_k
    shapes = (
        (m, k),
        (384, n, k),
        (t, 6, n),
        (m, 1),
        (384, n, 1),
        (t, 6),
        (cap,),
        (groups,),
        (1,),
    )
    tensors = (a, b, c, sa, sb, router, perm, expert, post)
    if any(
        x is None
        or x.device != a.device
        or x.shape != shape
        or x.dtype != dtype
        or not x.is_contiguous()
        for x, shape, dtype in zip(tensors, shapes, _DTYPES)
    ):
        return False
    if t == 1024 and top_k == 6 and tile_m == 32:
        dsv4_w13_grouped[(564 * 6,)](
            a,
            b,
            c,
            sa,
            sb,
            perm,
            expert,
            post,
            1,
            128,
            128,
            128,
            0,
            num_warps=4,
            num_stages=2,
        )
        return True
    if t == 16 and top_k == 1 and tile_m == 16:
        # T16 W2: one 256-channel panel per program, staggered by expert.
        dsv4_decode_i8[(96 * 28,)](
            a,
            b,
            c,
            sa,
            sb,
            router,
            perm,
            expert,
            post,
            7168,
            384,
            1,
            256,
            128,
            1,
            1,
            1,
            num_warps=4,
            num_stages=1,
        )
        return True
    # Best fixed tiles from g1/g2 across routing distributions, measured again below.
    bn = 64 if top_k == 6 and tile_m == 16 else 128
    bk = 256 if top_k == 6 else 128
    dsv4_moe_routed_i8[(groups * (n // bn),)](
        *tensors,
        routes,
        cap,
        n,
        k,
        top_k,
        tile_m,
        bn,
        bk,
        num_warps=4,
        num_stages=1 if top_k == 6 and tile_m == 32 else (3 if top_k == 1 else 2),
    )
    return True
