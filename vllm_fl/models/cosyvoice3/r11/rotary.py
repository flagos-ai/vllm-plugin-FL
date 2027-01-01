# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Fuse Q and K partial interleaved RoPE after a packed DiT projection."""

import torch
import triton
import triton.language as tl


@triton.jit
def cv3_flow_rotary_qk(
    Q,
    K,
    F,
    O,
    T,
    WIDTH,
    XB,
    XT,
    FB,
    FT,
    FD,
    OFFSET,
    STRIDE,
    QS,
    KS,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    b = row // T
    t = row % T
    src = b * XB + t * XT
    dst = row * WIDTH
    if tile == 0:
        d = tl.arange(0, R)
        q = tl.load(Q + src + d).to(tl.float32)
        k = tl.load(K + src + d).to(tl.float32)
        q_pair = tl.load(Q + src + (d ^ 1)).to(tl.float32)
        k_pair = tl.load(K + src + (d ^ 1)).to(tl.float32)
        phase = tl.load(F + b * FB + (t + OFFSET) * FT + d * FD)
        c = tl.cos(phase)
        s = tl.sin(phase)
        q_rot = q * (c * QS) + tl.where(d % 2 == 0, -q_pair, q_pair) * (s * QS)
        k_rot = k * (c * KS) + tl.where(d % 2 == 0, -k_pair, k_pair) * (s * KS)
        tl.store(O + dst + d, q_rot)
        tl.store(O + STRIDE + dst + d, k_rot)
    else:
        tail = R + (tile - 1) * BLOCK + tl.arange(0, BLOCK)
        xq = tl.load(Q + src + tail, tail < WIDTH, 0.0)
        xk = tl.load(K + src + tail, tail < WIDTH, 0.0)
        tl.store(O + dst + tail, xq, tail < WIDTH)
        tl.store(O + STRIDE + dst + tail, xk, tail < WIDTH)


def apply(q, k, freqs, scale=None):
    if not (
        q.ndim == freqs.ndim == 3
        and q.shape == k.shape
        and q.stride() == k.stride()
        and q.stride(2) == 1
        and q.is_cuda
        and q.device == k.device == freqs.device
        and q.dtype == k.dtype == torch.float16
        and freqs.dtype == torch.float32
        and freqs.size(0) in (1, q.size(0))
        and freqs.size(1) >= q.size(1)
        and freqs.size(2) == 64
        and q.size(2) >= 64
        and (scale is None or isinstance(scale, (float, int)))
    ):
        raise ValueError(
            "Expected packed FP16 DiT Q and K with partial FP32 rotary frequencies"
        )
    # Q and K share the same stride arguments in the rotary kernel.
    if q.is_neg() or k.is_neg():
        q = q.resolve_neg().contiguous()
        k = k.resolve_neg().contiguous()
    if freqs.is_neg():
        freqs = freqs.resolve_neg()
    qs, ks = (1.0, 1.0) if scale is None else (float(scale), float(scale**-1.0))
    b, t, w = q.shape
    out = torch.empty((2, b, t, w), dtype=q.dtype, device=q.device)
    if q.numel():
        fb = 0 if freqs.size(0) == 1 else freqs.stride(0)
        cv3_flow_rotary_qk[(1 + triton.cdiv(w - 64, 256), b * t)](
            q,
            k,
            freqs,
            out,
            t,
            w,
            q.stride(0),
            q.stride(1),
            fb,
            freqs.stride(1),
            freqs.stride(2),
            freqs.size(1) - t,
            q.numel(),
            qs,
            ks,
            R=64,
            BLOCK=256,
        )
    return out.unbind(0)
