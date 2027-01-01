# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Specialized TP8 QNorm + rotary embedding + indexed BF16 writes, tiles frozen per shape."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _pair_rn(even, odd, cos, sin):
    # Match the native C550 FP32 rounding boundaries. Do not contract either sum to FMA.
    re = libdevice.add_rn(libdevice.mul_rn(even, cos), -libdevice.mul_rn(odd, sin))
    im = libdevice.add_rn(libdevice.mul_rn(even, sin), libdevice.mul_rn(odd, cos))
    return re, im


@triton.jit
def _cache16_group(
    Q,
    KV,
    CACHE,
    SLOTS,
    POS,
    TABLE,
    qtiles,
    cache_rows,
    max_pos,
    eps,
    H: tl.constexpr,
    K: tl.constexpr,
    PACK: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile < qtiles:
        token = tile // (16 // H)
        p = tl.load(POS + token)
        if (p < 0) | (p >= max_pos):
            return
        # T <= 1024, so dense query offsets provably fit in signed 32 bits.
        rows = (tile * H + tl.arange(0, H))[:, None]
        col = tl.arange(0, 512)[None, :]
        row = Q + rows * 512
        x = tl.load(row + col).to(tl.float32)
        scale = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / 512) + eps)[:, None]
        if PACK:
            # Rotate the register-resident tail; issue one contiguous BF16 store.
            pair = tl.arange(0, 256)[None, :]
            freq = TABLE + p * 64 + (pair % 32)
            cos = tl.load(freq)
            sin = tl.load(freq + 32)
            even, odd = tl.split(tl.reshape(x * scale, (H, 256, 2)))
            re, im = _pair_rn(even, odd, cos, sin)
            result = tl.join(
                tl.where(pair >= 224, re, even), tl.where(pair >= 224, im, odd)
            )
            tl.store(row + col, tl.reshape(result, (H, 512)))
        else:
            # Smaller groups increase occupancy in the decode launch. Keep a
            # separate aligned tail load so only 32 pairs do rotary arithmetic.
            pair = tl.arange(0, 32)[None, :]
            freq = TABLE + p * 64 + pair
            tail = row + 448 + tl.arange(0, 64)[None, :]
            rot = tl.load(tail).to(tl.float32) * scale
            even, odd = tl.split(tl.reshape(rot, (H, 32, 2)))
            re, im = _pair_rn(even, odd, tl.load(freq), tl.load(freq + 32))
            tl.store(row + col, x * scale, col < 448)
            tl.store(tail, tl.reshape(tl.join(re, im), (H, 64)))
        return

    # The specialization accepts only I=N divisible by K. Keep slot and position
    # checks in the kernel, since both can change after graph capture.
    token = (tile - qtiles) * K + tl.arange(0, K)
    slot = tl.load(SLOTS + token)
    p = tl.load(POS + token)
    active = (slot >= 0) & (slot < cache_rows) & (p >= 0) & (p < max_pos)
    safe_slot = tl.where(active, slot, 0).to(tl.int64)
    safe_pos = tl.where(active, p, 0).to(tl.int64)
    src = KV + (token * 512)[:, None]
    # Last-page offsets exceed signed 32-bit even in BF16 elements.
    page = (safe_slot // 64).to(tl.int64)
    stride = tl.full((K,), PAGE_STRIDE, tl.int64)
    offset = page * stride + (safe_slot % 64) * 512
    dst = CACHE + offset[:, None]
    col = tl.arange(0, 512)[None, :]
    valid = active[:, None] & (col < 448)
    tl.store(dst + col, tl.load(src + col, valid, other=0), valid)
    offs = 448 + tl.arange(0, 64)[None, :]
    rot = tl.load(src + offs, active[:, None], other=0).to(tl.float32)
    freq = TABLE + (safe_pos * 64)[:, None] + tl.arange(0, 32)[None, :]
    even, odd = tl.split(tl.reshape(rot, (K, 32, 2)))
    re, im = _pair_rn(even, odd, tl.load(freq), tl.load(freq + 32))
    tl.store(dst + offs, tl.reshape(tl.join(re, im), (K, 64)), active[:, None])


def cache16(
    config, q, kv, cache, slots, positions, table, eps, block, apply_q_norm=True
):
    # Reject unsupported layouts before launching. Never silently fall back inside the probe.
    tensors = (q, kv, cache, slots, positions, table)
    if not all(
        t.is_cuda and t.device == q.device and t.is_contiguous() for t in tensors
    ):
        raise ValueError("Requires dense colocated device tensors")
    if tuple(t.dtype for t in tensors) != (torch.bfloat16,) * 3 + (torch.int64,) * 2 + (
        torch.float32,
    ):
        raise TypeError("Unexpected layout or dtype")
    n = q.shape[0]
    h, k, pack, warps = config
    if not (
        n in (16, 1024)
        and q.shape == (n, 16, 512)
        and kv.shape == (n, 512)
        and slots.shape == positions.shape == (n,)
        and table.ndim == 2
        and table.shape[1] == 64
        and table.shape[0] > 0
        and cache.ndim == 3
        and cache.shape[0] > 0
        and block == 64
        and cache.shape[1:] == (64, 512)
        and apply_q_norm is True
        and h in (1, 2, 4, 8)
        and k in (1, 2, 4, 8)
        and n % k == 0
        and warps in (1, 2, 4, 8)
    ):
        raise ValueError("Unsupported specialization")
    qtiles = n * (16 // h)
    grid = (qtiles + n // k,)
    _cache16_group[grid](
        q,
        kv,
        cache,
        slots,
        positions,
        table,
        qtiles,
        cache.shape[0] * 64,
        table.shape[0],
        eps,
        PAGE_STRIDE=cache.stride(0),
        H=h,
        K=k,
        PACK=pack,
        num_warps=warps,
    )
