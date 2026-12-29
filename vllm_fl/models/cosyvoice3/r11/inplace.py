# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Keep dynamic TTS sequence lengths out of compile-time constants and restore the HiFT matvec."""

import torch
import triton
import triton.language as tl

from .audio import require


@triton.jit(
    do_not_specialize=[
        "N",
        "C",
        "H",
        "W",
        "XB",
        "XC",
        "XH",
        "XW",
        "YB",
        "YC",
        "YH",
        "YW",
    ]
)
def cv3_add_inplace(
    X, Y, N, C, H, W, XB, XC, XH, XW, YB, YC, YH, YW, BLOCK: tl.constexpr
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    b = i // W // H // C
    c = (i // W // H) % C
    h = (i // W) % H
    w = i % W
    off = b * XB + c * XC + h * XH + w * XW
    v = tl.load(X + off, i < N, 0)
    z = tl.load(Y + b * YB + c * YC + h * YH + w * YW, i < N, 0)
    tl.store(X + off, v + z, i < N)


def increment(x, y, *, alpha=1):
    require(
        isinstance(y, torch.Tensor)
        and x.is_cuda
        and x.device == y.device
        and x.ndim <= 4
        and alpha == 1
        and x.dtype == y.dtype
        and x.dtype
        in (torch.int32, torch.int64, torch.float16, torch.float32, torch.float64),
        "Unsupported TTS add_ operands "
        + repr((x.shape, x.dtype, getattr(y, "dtype", type(y)), alpha)),
    )
    if x.is_neg():
        # Physical -x must accumulate -y to add y to the logical view.
        y = y.neg()
    elif y.is_neg():
        y = y.resolve_neg()
    if x.numel():
        if y.shape != x.shape:
            y = y.expand(x.shape)
        pre = (0,) * (4 - x.ndim)
        dims = (1,) * (4 - x.ndim) + tuple(x.shape)
        cv3_add_inplace[(triton.cdiv(x.numel(), 512),)](
            x,
            y,
            x.numel(),
            *dims[1:],
            *(pre + tuple(x.stride())),
            *(pre + tuple(y.stride())),
            BLOCK=512,
        )
    return x


@triton.jit(do_not_specialize=["N", "W", "X0", "X1", "Y0", "Y1"])
def cv3_mask_ge(X, Y, O, N, W, X0, X1, Y0, Y1, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    r = i // W
    c = i % W
    x = tl.load(X + r * X0 + c * X1, i < N, 0)
    y = tl.load(Y + r * Y0 + c * Y1, i < N, 0)
    tl.store(O + i, x >= y, i < N)


def ge(x, y):
    require(
        x.is_cuda
        and x.device == y.device
        and x.ndim == 2
        and x.dtype in (torch.int32, torch.int64)
        and y.dtype in (torch.int32, torch.int64),
        "Unexpected duration comparison layout",
    )
    if x.is_neg():
        x = x.resolve_neg()
    if y.is_neg():
        y = y.resolve_neg()
    y = y.expand(x.shape)
    z = torch.empty(x.shape, device=x.device, dtype=torch.bool)
    if x.numel():
        cv3_mask_ge[(triton.cdiv(x.numel(), 256),)](
            x, y, z, x.numel(), x.size(1), *x.stride(), *y.stride(), BLOCK=256
        )
    return z


def project(self, x):
    # The original noncontiguous [B,T,9] input is evaluated as a half BMM followed
    # by a half add_. Keep this order even if an earlier fusion made x contiguous.
    require(
        x.is_cuda
        and x.ndim == 3
        and x.size(-1) == 9
        and self.weight.shape == (1, 9)
        and self.bias.shape == (1,)
        and self.weight.device == x.device == self.bias.device,
        "Expected 9-channel harmonic source projection",
    )
    if not (x.dtype == self.weight.dtype == self.bias.dtype == torch.float16):
        require(
            torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.float16,
            "Source projection must be on the FP16 inference path",
        )
    w = self.weight.to(torch.float16).t().unsqueeze(0).expand(x.size(0), -1, -1)
    out = torch.bmm(x.to(torch.float16), w)
    return out.add_(self.bias.to(torch.float16))


CUSTOM = {"add_.Tensor": increment, "ge.Tensor": ge}
