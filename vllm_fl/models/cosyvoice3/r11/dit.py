# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Fixed-tile inference kernels for common flow shapes. No tuning and no native redispatch."""

import torch
import triton
import triton.language as tl

from .audio import require


@triton.jit
def cv3_layer_norm_f32(X, Y, MEAN, RSIG, EPS, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    off = row * WIDTH + tl.arange(0, WIDTH)
    x = tl.load(X + off)
    mu = tl.sum(x, 0) / WIDTH
    centered = x - mu
    var = tl.sum(centered * centered, 0) / WIDTH
    rstd = 1.0 / tl.sqrt(var + EPS)
    tl.store(Y + off, centered * rstd)
    tl.store(MEAN + row, mu)
    tl.store(RSIG + row, rstd)


def layer_norm(x, normalized_shape, weight, bias, eps):
    require(
        x.is_cuda
        and x.dtype == torch.float32
        and x.size(-1) == 1024
        and x.is_contiguous()
        and tuple(normalized_shape) == (1024,)
        and weight is None
        and bias is None,
        "Expected DiT no-affine float32 layer norm",
    )
    y = torch.empty_like(x)
    m = torch.empty((*x.shape[:-1], 1), device=x.device, dtype=x.dtype)
    r = torch.empty_like(m)
    cv3_layer_norm_f32[(m.numel(),)](x, y, m, r, float(eps), WIDTH=1024)
    return y, m, r


@triton.jit
def cv3_dit_unary(
    X,
    Y,
    N,
    W,
    H,
    C,
    SB,
    SC,
    SH,
    SW,
    STRIDED: tl.constexpr,
    KIND: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if STRIDED:
        off = (
            (i // W // H // C) * SB
            + ((i // W // H) % C) * SC
            + ((i // W) % H) * SH
            + (i % W) * SW
        )
    else:
        off = i
    v = tl.load(X + off, i < N, 0)
    if KIND == 0:
        z = v == 0
    elif KIND == 1:
        z = -v
    elif KIND == 2:
        z = tl.sin(v.to(tl.float32))
    elif KIND == 3:
        z = tl.cos(v.to(tl.float32))
    elif KIND == 4:
        a = v.to(tl.float32)
        z = a / (1.0 + tl.exp(-a))
    elif KIND == 5:
        a = v.to(tl.float32)
        p = 0.7978845608028654 * (a + 0.044715 * a * a * a)
        # x*(1+tanh(p))/2 == x/(1+exp(-2p)).
        z = a / (1.0 + tl.exp(-2.0 * p))
    else:
        a = v.to(tl.float32)
        z = a * 0.5 * (1.0 + tl.erf(a * 0.7071067811865476))
    tl.store(Y + i, z, i < N)


def unary(x, kind, out=None):
    require(
        x.is_cuda
        and x.ndim <= 4
        and (
            x.dtype == torch.bool
            if kind == 0
            else x.dtype in (torch.float32, torch.float16)
        ),
        "Unexpected DiT unary input",
    )
    if out is None:
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    else:
        if out.numel() == 0:
            out.resize_(x.shape)
        require(
            out.dtype == x.dtype
            and x.device == out.device
            and out.is_contiguous()
            and out.shape == x.shape,
            "Expected contiguous unary output",
        )
    if x.numel():
        D = (1,) * (4 - x.ndim) + tuple(x.shape)
        S = (0,) * (4 - x.ndim) + tuple(x.stride())
        cv3_dit_unary[(triton.cdiv(x.numel(), 512),)](
            x,
            out,
            x.numel(),
            D[3],
            D[2],
            D[1],
            *S,
            STRIDED=not x.is_contiguous(),
            KIND=kind,
            BLOCK=512,
        )
    return out


def bool_not(x, *, out=None):
    return unary(x, 0, out)


def neg(x):
    return unary(x, 1)


def silu(x):
    return unary(x, 4)


CUSTOM = {
    "native_layer_norm": layer_norm,
    "logical_not": bool_not,
    "logical_not.out": bool_not,
    "bitwise_not": bool_not,
    "neg": neg,
    "silu": silu,
}
