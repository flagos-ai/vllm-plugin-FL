# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Optional inference-only CUDA implementations compiled by FlagTree for CosyVoice."""

import torch
import triton
import triton.language as tl

from .audio import require


@triton.jit
def cv3_linear_1d(
    X, O, C, W, TARGET, N, SB, SC, SW, SCALE, CORNERS: tl.constexpr, BLOCK: tl.constexpr
):
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    base = (j // TARGET // C) * SB + (j // TARGET % C) * SC
    w = (j % TARGET).to(tl.float32)
    if CORNERS:  # noqa: SIM108
        src = w * SCALE
    else:
        src = tl.maximum(0.0, (w + 0.5) * SCALE - 0.5)
    left = tl.minimum(src.to(tl.int32), W - 1)
    right = tl.minimum(left + 1, W - 1)
    frac = src - left.to(tl.float32)
    lo = tl.load(X + base + left * SW, j < N, 0.0)
    hi = tl.load(X + base + right * SW, j < N, 0.0)
    tl.store(O + j, (1.0 - frac) * lo + frac * hi, j < N)


def linear(x, output_size, align_corners, scales=None):
    if x.is_neg():
        x = x.resolve_neg()
    require(
        x.is_cuda and x.ndim == 3 and x.dtype == torch.float32,
        "Expected HiFT float32 interpolation",
    )
    b, c, w = x.shape
    out_w = int(output_size[0])
    y = torch.empty((b, c, out_w), device=x.device, dtype=x.dtype)
    if align_corners:
        scale = (w - 1) / (out_w - 1) if out_w > 1 else 0.0
    else:
        scale = 1.0 / scales if scales is not None and scales > 0 else w / out_w
    cv3_linear_1d[(triton.cdiv(y.numel(), 256),)](
        x,
        y,
        c,
        w,
        out_w,
        y.numel(),
        *x.stride(),
        scale,
        CORNERS=align_corners,
        BLOCK=256,
    )
    return y


@triton.jit
def cv3_scalar_mask_fill(
    X, M, VALUE, N, W, H, C, XB, XC, XH, XW, MB, MC, MH, MW, BLOCK: tl.constexpr
):
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    b = j // W // H // C
    c = (j // W // H) % C
    h = (j // W) % H
    w = j % W
    flag = tl.load(M + b * MB + c * MC + h * MH + w * MW, j < N, 0)
    tl.store(X + b * XB + c * XC + h * XH + w * XW, VALUE, (j < N) & (flag != 0))


def masked_fill_(x, mask, value):
    require(
        x.ndim <= 4
        and x.is_cuda
        and x.dtype in (torch.float16, torch.float32)
        and x.device == mask.device
        and mask.dtype == torch.bool
        and isinstance(value, (float, int)),
        "Expected scalar masked_fill_ on CosyVoice activations",
    )
    # The in-place kernel writes the raw storage of the existing view.
    if x.is_neg():
        value = -float(value)
    m = mask.expand(x.shape)
    if x.numel():
        dims = (1,) * (4 - x.ndim) + tuple(x.shape)
        padding = (0,) * (4 - x.ndim)
        cv3_scalar_mask_fill[(triton.cdiv(x.numel(), 256),)](
            x,
            m,
            float(value),
            x.numel(),
            dims[3],
            dims[2],
            dims[1],
            *(padding + tuple(x.stride())),
            *(padding + tuple(m.stride())),
            BLOCK=256,
        )
    return x


@triton.jit
def cv3_nearest_1d(X, Y, C, W, TARGET, N, SB, SC, SW, SCALE, BLOCK: tl.constexpr):
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    base = (j // TARGET // C) * SB + (j // TARGET % C) * SC
    t = (j % TARGET).to(tl.float32)
    position = tl.minimum((t * SCALE).to(tl.int32), W - 1)
    v = tl.load(X + base + position * SW, j < N, 0.0)
    tl.store(Y + j, v, j < N)


def nearest(x, output_size, scales=None):
    if x.is_neg():
        x = x.resolve_neg()
    require(
        x.is_cuda and x.ndim == 3 and x.dtype == torch.float32,
        "Expected HiFT [N,C,W] FP32",
    )
    b, c, w = x.shape
    target = int(output_size[0])
    y = torch.empty((b, c, target), device=x.device, dtype=x.dtype)
    scale = 1.0 / scales if scales is not None and scales > 0 else w / target
    if y.numel():
        cv3_nearest_1d[(triton.cdiv(y.numel(), 256),)](
            x, y, c, w, target, y.numel(), *x.stride(), scale, BLOCK=256
        )
    return y


@triton.jit
def cv3_lrelu(X, Y, C, W, N, SB, SC, SW, SLOPE, BLOCK: tl.constexpr):
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offset = (j // W // C) * SB + (j // W % C) * SC + (j % W) * SW
    v = tl.load(X + offset, j < N, 0.0).to(tl.float32)
    tl.store(Y + j, tl.where(v > 0.0, v, v * SLOPE), j < N)


def leaky(x, negative_slope=0.01):
    if x.is_neg():
        x = x.resolve_neg()
    require(
        x.is_cuda and x.ndim == 3 and x.dtype in (torch.float16, torch.float32),
        "Expected HiFT [N,C,W] activations",
    )
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    if x.numel():
        cv3_lrelu[(triton.cdiv(x.numel(), 256),)](
            x,
            y,
            x.size(1),
            x.size(2),
            x.numel(),
            *x.stride(),
            float(negative_slope),
            BLOCK=256,
        )
    return y


CUSTOM = {
    "upsample_linear1d": linear,
    "masked_fill_.Scalar": masked_fill_,
    "upsample_nearest1d": nearest,
    "leaky_relu": leaky,
}
