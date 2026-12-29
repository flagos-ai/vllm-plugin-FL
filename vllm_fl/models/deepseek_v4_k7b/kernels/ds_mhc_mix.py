# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""FlagTree implementation of the DSv4 mHC mixing epilogue, including weighted RMSNorm (v2 direct CompiledKernel.run)."""

from importlib import import_module

import triton
import triton.language as tl
from ds_triton_fast import FastTritonKernel
from triton.language.extra import libdevice


@triton.jit
def _sigmoid(x):
    return tl.div_rn(1.0, 1.0 + libdevice.exp(-x))


@triton.jit
def dsv4_mhc_pre_mix_kernel(
    PROJ,
    SQUARES,
    SCALE,
    BASE,
    RES,
    POST,
    COMB,
    OUT,
    WEIGHT,
    RES_OUT,
    N,
    H: tl.constexpr,
    SPLITS: tl.constexpr,
    STRIDE: tl.constexpr,
    RMS_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    SINK_EPS: tl.constexpr,
    POST_MULT: tl.constexpr,
    REPEAT: tl.constexpr,
    NORM_EPS: tl.constexpr,
    NORM: tl.constexpr,
    BROADCAST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    stream = tl.arange(0, 4)
    mat = tl.arange(0, 16)
    pre = tl.full((4,), 0.0, tl.float32)
    post = tl.full((4,), 0.0, tl.float32)
    comb = tl.full((16,), 0.0, tl.float32)
    sq = 0.0
    for split in tl.static_range(SPLITS):
        sq += tl.load(SQUARES + split * N + token)
        projected = PROJ + (split * N + token) * STRIDE
        pre += tl.load(projected + stream)
        post += tl.load(projected + 4 + stream)
        comb += tl.load(projected + 8 + mat)
    denom: tl.constexpr = H if BROADCAST else 4 * H
    scale = tl.rsqrt(sq / denom + RMS_EPS)
    pre = _sigmoid((pre * scale) * tl.load(SCALE) + tl.load(BASE + stream)) + PRE_EPS
    post = (
        _sigmoid((post * scale) * tl.load(SCALE + 1) + tl.load(BASE + 4 + stream))
        * POST_MULT
    )
    tl.store(POST + token * 4 + stream, post)
    cm = tl.reshape(
        (comb * scale) * tl.load(SCALE + 2) + tl.load(BASE + 8 + mat), (4, 4)
    )
    cm = tl.exp(cm - tl.max(cm, axis=1)[:, None])
    cm = cm / tl.sum(cm, axis=1)[:, None] + SINK_EPS
    cm = cm / (tl.sum(cm, axis=0)[None, :] + SINK_EPS)
    for _ in range(REPEAT - 1):
        cm = cm / (tl.sum(cm, axis=1)[:, None] + SINK_EPS)
        cm = cm / (tl.sum(cm, axis=0)[None, :] + SINK_EPS)
    tl.store(COMB + token * 16 + mat, tl.reshape(cm, (16,)))

    h = tl.arange(0, BLOCK)
    mix = tl.full((BLOCK,), 0, tl.float32)
    for j in tl.static_range(4):
        if BROADCAST:
            residual = tl.load(RES + token * H + h, mask=h < H, other=0.0)
            tl.store(RES_OUT + (token * 4 + j) * H + h, residual, mask=h < H)
        else:
            residual = tl.load(RES + (token * 4 + j) * H + h, mask=h < H, other=0.0)
        gate = tl.sum(tl.where(stream == j, pre, 0.0), axis=0)
        mix = tl.fma(residual.to(tl.float32), gate, mix)
    if NORM:
        rms = tl.rsqrt(tl.sum(mix * mix, axis=0) / H + NORM_EPS)
        w = tl.load(WEIGHT + h, mask=h < H, other=0.0).to(tl.float32)
        mix = mix.to(tl.bfloat16).to(tl.float32) * rms * w
    tl.store(OUT + token * H + h, mix, mask=h < H)


_PRE_MIX_L = FastTritonKernel(dsv4_mhc_pre_mix_kernel, num_warps=4, num_stages=1)


def _run(
    gemm,
    sq,
    scale,
    base,
    residual,
    post,
    comb,
    out,
    h,
    rms,
    pre,
    sink,
    mult,
    repeat,
    splits,
    hc,
    weight=None,
    norm_eps=0.0,
    broadcast_out=None,
    gemm_last_dim=-1,
):
    n = residual.shape[0]
    if hc != 4 or gemm.shape[:2] != (splits, n) or sq.shape != (splits, n):
        raise ValueError("Expected DSv4 HC4 and native split-major partials")
    g_stride = gemm.shape[2]
    if g_stride != (24 if gemm_last_dim < 0 else gemm_last_dim) or g_stride < 24:
        raise ValueError("Invalid native mHC projection stride")
    if not n:
        return
    w_arg = out if weight is None else weight
    b_arg = out if broadcast_out is None else broadcast_out
    has_norm = weight is not None
    has_bcast = broadcast_out is not None
    blk = triton.next_power_of_2(h)
    dev_idx = residual.device.index
    key = (
        dev_idx,
        gemm.dtype,
        sq.dtype,
        scale.dtype,
        base.dtype,
        residual.dtype,
        post.dtype,
        comb.dtype,
        out.dtype,
        w_arg.dtype,
        b_arg.dtype,
        (gemm.data_ptr() & 15) == 0,
        (sq.data_ptr() & 15) == 0,
        (scale.data_ptr() & 15) == 0,
        (base.data_ptr() & 15) == 0,
        (residual.data_ptr() & 15) == 0,
        (post.data_ptr() & 15) == 0,
        (comb.data_ptr() & 15) == 0,
        (out.data_ptr() & 15) == 0,
        (w_arg.data_ptr() & 15) == 0,
        (b_arg.data_ptr() & 15) == 0,
        n == 1,
        (n & 15) == 0,
        h,
        splits,
        g_stride,
        rms,
        pre,
        sink,
        mult,
        repeat,
        norm_eps,
        has_norm,
        has_bcast,
        blk,
    )
    _PRE_MIX_L.launch(
        dev_idx,
        n,
        1,
        1,
        key,
        gemm,
        sq,
        scale,
        base,
        residual,
        post,
        comb,
        out,
        w_arg,
        b_arg,
        n,
        h,
        splits,
        g_stride,
        rms,
        pre,
        sink,
        mult,
        repeat,
        norm_eps,
        has_norm,
        has_bcast,
        blk,
    )


def plain(
    gemm,
    sq,
    scale,
    base,
    residual,
    post,
    comb,
    out,
    h,
    rms,
    pre,
    sink,
    mult,
    repeat,
    n_splits=16,
    hc_mult=4,
):
    _run(
        gemm,
        sq,
        scale,
        base,
        residual,
        post,
        comb,
        out,
        h,
        rms,
        pre,
        sink,
        mult,
        repeat,
        n_splits,
        hc_mult,
    )


def normalized(
    gemm,
    sq,
    scale,
    base,
    residual,
    post,
    comb,
    out,
    weight,
    h,
    rms,
    pre,
    sink,
    mult,
    repeat,
    norm_eps,
    n_splits=16,
    hc_mult=4,
    gemm_last_dim=-1,
):
    _run(
        gemm,
        sq,
        scale,
        base,
        residual,
        post,
        comb,
        out,
        h,
        rms,
        pre,
        sink,
        mult,
        repeat,
        n_splits,
        hc_mult,
        weight,
        norm_eps,
        gemm_last_dim=gemm_last_dim,
    )


def broadcast(
    gemm,
    sq,
    scale,
    base,
    residual,
    residual_out,
    post,
    comb,
    out,
    weight,
    h,
    rms,
    pre,
    sink,
    mult,
    repeat,
    norm_eps,
    n_splits=1,
    hc_mult=4,
    gemm_last_dim=-1,
):
    _run(
        gemm,
        sq,
        scale,
        base,
        residual,
        post,
        comb,
        out,
        h,
        rms,
        pre,
        sink,
        mult,
        repeat,
        n_splits,
        hc_mult,
        weight,
        norm_eps,
        residual_out,
        gemm_last_dim,
    )


def install():
    module = import_module("vllm_metax.model_executor.kernels.mhc.tilelang_kernels")
    for name, function in (
        ("mhc_pre_big_fuse_tilelang", plain),
        ("mhc_pre_big_fuse_with_norm_tilelang", normalized),
        ("mhc_pre_big_fuse_broadcast_with_norm_tilelang", broadcast),
    ):
        if not callable(getattr(module, name)):
            raise ValueError(f"Unavailable native mHC epilogue: {name}")
        setattr(module, name, function)
