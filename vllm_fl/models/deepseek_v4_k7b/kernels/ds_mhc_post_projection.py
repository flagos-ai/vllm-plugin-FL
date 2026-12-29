# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""FlagTree implementation of the C550 mHC small-batch post/projection (D71, v2 direct CompiledKernel.run)."""

from importlib import import_module

import torch
import triton
import triton.language as tl
from ds_triton_fast import FastTritonKernel


@triton.jit
def _c550_reduce(values, ROWS: tl.constexpr, LANES: tl.constexpr):
    tl.static_assert(LANES == 256)
    values = tl.reshape(values, (ROWS, 4, 64))
    for power in tl.static_range(6):
        pairs = tl.permute(tl.reshape(values, (ROWS, 4, 2, 32 >> power)), (0, 1, 3, 2))
        left, right = tl.split(pairs)
        values = left + right
    even, odd = tl.split(tl.reshape(values, (ROWS, 2, 2)))
    wave0, wave2 = tl.split(even)
    wave1, wave3 = tl.split(odd)
    return ((wave0 + wave1) + wave2) + wave3


@triton.jit
def dsv4_mhc_post_projection_kernel(
    MIX,
    RES,
    POST,
    X,
    WEIGHT,
    PROJ,
    SQUARES,
    OUT,
    TOKENS,
    HC: tl.constexpr,
    H: tl.constexpr,
    WIDTH: tl.constexpr,
    OUTPUTS: tl.constexpr,
    BLOCK: tl.constexpr,
    CHANNELS: tl.constexpr,
):
    token = tl.program_id(0)
    tile = tl.program_id(1)
    split = tl.program_id(2)
    lane = tl.arange(0, BLOCK)
    channels = tile * CHANNELS + tl.arange(0, CHANNELS)
    ch_mask = channels < OUTPUTS
    acc = tl.full((CHANNELS, BLOCK), 0, tl.float32)
    squares = tl.full((BLOCK,), 0, tl.float32)

    if HC == 4:
        m00 = tl.load(MIX + token * 16 + 0)
        m01 = tl.load(MIX + token * 16 + 1)
        m02 = tl.load(MIX + token * 16 + 2)
        m03 = tl.load(MIX + token * 16 + 3)
        m10 = tl.load(MIX + token * 16 + 4)
        m11 = tl.load(MIX + token * 16 + 5)
        m12 = tl.load(MIX + token * 16 + 6)
        m13 = tl.load(MIX + token * 16 + 7)
        m20 = tl.load(MIX + token * 16 + 8)
        m21 = tl.load(MIX + token * 16 + 9)
        m22 = tl.load(MIX + token * 16 + 10)
        m23 = tl.load(MIX + token * 16 + 11)
        m30 = tl.load(MIX + token * 16 + 12)
        m31 = tl.load(MIX + token * 16 + 13)
        m32 = tl.load(MIX + token * 16 + 14)
        m33 = tl.load(MIX + token * 16 + 15)
        p0 = tl.load(POST + token * 4 + 0)
        p1 = tl.load(POST + token * 4 + 1)
        p2 = tl.load(POST + token * 4 + 2)
        p3 = tl.load(POST + token * 4 + 3)
        for part in tl.static_range(triton.cdiv(WIDTH, BLOCK)):
            step = part * BLOCK + lane
            h = split * WIDTH + step
            valid = step < WIDTH
            x = tl.load(X + token * H + h, valid, 0.0).to(tl.float32)
            r0 = tl.load(RES + (token * 4 + 0) * H + h, valid, 0.0).to(tl.float32)
            r1 = tl.load(RES + (token * 4 + 1) * H + h, valid, 0.0).to(tl.float32)
            r2 = tl.load(RES + (token * 4 + 2) * H + h, valid, 0.0).to(tl.float32)
            r3 = tl.load(RES + (token * 4 + 3) * H + h, valid, 0.0).to(tl.float32)
            for j in tl.static_range(4):
                if j == 0:
                    value = tl.fma(
                        m30,
                        r3,
                        tl.fma(m20, r2, tl.fma(m10, r1, tl.fma(p0, x, m00 * r0))),
                    )
                elif j == 1:
                    value = tl.fma(
                        m31,
                        r3,
                        tl.fma(m21, r2, tl.fma(m11, r1, tl.fma(p1, x, m01 * r0))),
                    )
                elif j == 2:
                    value = tl.fma(
                        m32,
                        r3,
                        tl.fma(m22, r2, tl.fma(m12, r1, tl.fma(p2, x, m02 * r0))),
                    )
                else:
                    value = tl.fma(
                        m33,
                        r3,
                        tl.fma(m23, r2, tl.fma(m13, r1, tl.fma(p3, x, m03 * r0))),
                    )
                if tile == 0:
                    tl.store(OUT + (token * 4 + j) * H + h, value, valid)
                    squares = tl.fma(value, value, squares)
                weight = tl.load(
                    WEIGHT + ((channels * 4 + j) * H)[:, None] + h[None, :],
                    ch_mask[:, None] & valid[None, :],
                    0.0,
                )
                acc = tl.fma(weight, value[None, :], acc)
    else:
        for part in tl.static_range(triton.cdiv(WIDTH, BLOCK)):
            step = part * BLOCK + lane
            h = split * WIDTH + step
            valid = step < WIDTH
            x = tl.load(X + token * H + h, valid, 0.0).to(tl.float32)
            for j in tl.static_range(HC):
                weight0 = tl.load(MIX + token * HC * HC + j)
                residual0 = tl.load(RES + token * HC * H + h, valid, 0.0).to(tl.float32)
                value = tl.fma(tl.load(POST + token * HC + j), x, weight0 * residual0)
                for k in tl.static_range(1, HC):
                    weight = tl.load(MIX + (token * HC + k) * HC + j)
                    residual = tl.load(RES + (token * HC + k) * H + h, valid, 0.0).to(
                        tl.float32
                    )
                    value = tl.fma(weight, residual, value)
                if tile == 0:
                    tl.store(OUT + (token * HC + j) * H + h, value, valid)
                    squares = tl.fma(value, value, squares)
                weight = tl.load(
                    WEIGHT + ((channels * HC + j) * H)[:, None] + h[None, :],
                    ch_mask[:, None] & valid[None, :],
                    0.0,
                )
                acc = tl.fma(weight, value[None, :], acc)

    result = _c550_reduce(acc, CHANNELS, BLOCK)
    tl.store(PROJ + (split * TOKENS + token) * OUTPUTS + channels, result, ch_mask)
    if tile == 0:
        tl.store(
            SQUARES + split * TOKENS + token,
            tl.sum(_c550_reduce(squares[None, :], 1, BLOCK), axis=0),
        )


_PROJ_L = FastTritonKernel(dsv4_mhc_post_projection_kernel, num_warps=2, num_stages=1)
_FP32 = torch.float32
_BF16 = torch.bfloat16


def post_projection(
    comb_mix,
    residual_in,
    post_mix,
    x_in,
    weight_t,
    yp_out,
    rp_out,
    residual_out,
    hc,
    hidden,
    n_out,
    n_thr=256,
    h_blk=256,
    tile_n=1,
    split_k=1,
    *,
    n_splits=None,
):
    tokens = x_in.shape[0]
    splits = yp_out.shape[0]
    if (n_splits is not None and n_splits != splits) or (
        split_k != 1 and split_k != splits
    ):
        raise ValueError("mHC split count does not match projection storage")
    dev = x_in.device
    if (
        comb_mix.shape != (tokens, hc, hc)
        or comb_mix.dtype != _FP32
        or comb_mix.device != dev
        or not comb_mix.is_contiguous()
        or residual_in.shape != (tokens, hc, hidden)
        or residual_in.dtype != _BF16
        or residual_in.device != dev
        or not residual_in.is_contiguous()
        or post_mix.shape != (tokens, hc)
        or post_mix.dtype != _FP32
        or post_mix.device != dev
        or not post_mix.is_contiguous()
        or x_in.shape != (tokens, hidden)
        or x_in.dtype != _BF16
        or not x_in.is_contiguous()
        or weight_t.shape != (n_out, hc, hidden)
        or weight_t.dtype != _FP32
        or weight_t.device != dev
        or not weight_t.is_contiguous()
        or yp_out.shape != (splits, tokens, n_out)
        or yp_out.dtype != _FP32
        or yp_out.device != dev
        or not yp_out.is_contiguous()
        or rp_out.shape != (splits, tokens)
        or rp_out.dtype != _FP32
        or rp_out.device != dev
        or not rp_out.is_contiguous()
        or residual_out.shape != (tokens, hc, hidden)
        or residual_out.dtype != _BF16
        or residual_out.device != dev
        or not residual_out.is_contiguous()
    ):
        raise ValueError(
            "mHC received an incompatible contiguous C550 input or output buffer"
        )
    if not splits or hidden % splits:
        raise ValueError(
            "mHC projection requires equally sized hidden-dimension splits"
        )
    if tokens:
        channels = 8
        width = hidden // splits
        block = n_thr
        dev_idx = dev.index
        gy = (n_out + channels - 1) // channels
        key = (
            dev_idx,
            (comb_mix.data_ptr() & 15) == 0,
            (residual_in.data_ptr() & 15) == 0,
            (post_mix.data_ptr() & 15) == 0,
            (x_in.data_ptr() & 15) == 0,
            (weight_t.data_ptr() & 15) == 0,
            (yp_out.data_ptr() & 15) == 0,
            (rp_out.data_ptr() & 15) == 0,
            (residual_out.data_ptr() & 15) == 0,
            tokens == 1,
            (tokens & 15) == 0,
            hc,
            hidden,
            width,
            n_out,
            block,
            channels,
        )
        _PROJ_L.launch(
            dev_idx,
            tokens,
            gy,
            splits,
            key,
            comb_mix,
            residual_in,
            post_mix,
            x_in,
            weight_t,
            yp_out,
            rp_out,
            residual_out,
            tokens,
            hc,
            hidden,
            width,
            n_out,
            block,
            channels,
        )


def install():
    module = import_module("vllm_metax.model_executor.kernels.mhc.tilelang_kernels")
    if not callable(getattr(module, "mhc_fused_tilelang", None)):
        raise ValueError("Missing C550 mHC small-batch fusion")
    module.mhc_fused_tilelang = post_projection
