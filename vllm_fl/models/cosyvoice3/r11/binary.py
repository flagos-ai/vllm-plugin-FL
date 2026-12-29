# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Fixed-tile ATen math implementations for the traced CosyVoice3 inference workload."""

import torch
import triton
import triton.language as tl

from .audio import require


@triton.jit
def cv3_binary_math(
    X,
    Y,
    Z,
    N,
    C,
    H,
    W,
    XB,
    XC,
    XH,
    XW,
    YB,
    YC,
    YH,
    YW,
    ZB,
    ZC,
    ZH,
    ZW,
    ALPHA,
    IS_ADD: tl.constexpr,
    SCALAR_X: tl.constexpr,
    SCALAR_Y: tl.constexpr,
    DOUBLE: tl.constexpr,
    FLOAT: tl.constexpr,
    FLAT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if FLAT:
        ix = i
        iy = i
        iz = i
    else:
        b = i // W // H // C
        c = (i // W // H) % C
        h = (i // W) % H
        w = i % W
        ix = b * XB + c * XC + h * XH + w * XW
        iy = b * YB + c * YC + h * YH + w * YW
        iz = b * ZB + c * ZC + h * ZH + w * ZW
    if SCALAR_X:
        if FLOAT:  # noqa: SIM108
            a = tl.zeros((BLOCK,), tl.float32) + X
        else:
            a = X
    else:
        a = tl.load(X + ix, i < N, 0)
    if SCALAR_Y:
        if FLOAT:  # noqa: SIM108
            v = tl.zeros((BLOCK,), tl.float32) + Y
        else:
            v = Y
    else:
        v = tl.load(Y + iy, i < N, 0)
    if DOUBLE:
        if IS_ADD:
            z = a.to(tl.float64) + v.to(tl.float64) * ALPHA
        else:
            z = a.to(tl.float64) * v.to(tl.float64)
    elif FLOAT:
        if IS_ADD:
            z = a.to(tl.float32) + v.to(tl.float32) * ALPHA
        else:
            z = a.to(tl.float32) * v.to(tl.float32)
    else:
        if IS_ADD:  # noqa: SIM108
            z = a + v * ALPHA
        else:
            z = a * v
    tl.store(Z + iz, z, i < N)


def pad4(seq, value=0):
    return (value,) * (4 - len(seq)) + tuple(seq)


def output(shape, dtype, device, out):
    require(
        len(shape) <= 4
        and dtype
        in (
            torch.float16,
            torch.float32,
            torch.bfloat16,
            torch.int32,
            torch.int64,
            torch.bool,
            torch.float64,
            torch.uint8,
            torch.int8,
        ),
        "Unexpected CosyVoice math dtype or rank " + str((dtype, shape)),
    )
    if out is None:
        return torch.empty(shape, device=device, dtype=dtype)
    require(
        out.device == device and torch.can_cast(dtype, out.dtype),
        "Unexpected output type",
    )
    if out.shape != shape:
        require(out.numel() == 0, "Nonempty out shape mismatch")
        out.resize_(shape)
    return out


def operand(x):
    if isinstance(x, torch.Tensor):
        if x.is_cuda:
            return (x.resolve_neg() if x.is_neg() else x), False
        require(x.ndim == 0, "Expected a CPU scalar or a CUDA tensor")
        return x.item(), True
    require(isinstance(x, (float, int)), "Invalid scalar type")
    return x, True


def binary(a, b, alpha, out, is_add):
    dtype = torch.result_type(a, b)
    x, sx = operand(a)
    y, sy = operand(b)
    ref = y if sx else x
    require(sx or sy or x.device == y.device, "Cross-device math is unsupported")
    if sx or sy or x.shape == y.shape:
        shape = ref.shape
    else:
        shape = torch.broadcast_shapes(x.shape, y.shape)
        x = x.expand(shape)
        y = y.expand(shape)
    z = output(shape, dtype, ref.device, out)
    if z.is_neg():
        temp = torch.empty_like(z)
        return z.copy_(binary(a, b, alpha, temp, is_add))
    if not z.numel():
        return z
    if dtype == torch.float64 and (sx or sy):
        if sx:
            x, sx = torch.tensor(x, device=z.device, dtype=dtype).expand(shape), False
        if sy:
            y, sy = torch.tensor(y, device=z.device, dtype=dtype).expand(shape), False
    flat = (sx or x.is_contiguous()) and (sy or y.is_contiguous()) and z.is_contiguous()
    ds = pad4(shape, 1)
    xs = (0, 0, 0, 0) if sx else pad4(x.stride())
    ys = (0, 0, 0, 0) if sy else pad4(y.stride())
    cv3_binary_math[(triton.cdiv(z.numel(), 512),)](
        x,
        y,
        z,
        z.numel(),
        *ds[1:],
        *xs,
        *ys,
        *pad4(z.stride()),
        alpha,
        IS_ADD=is_add,
        SCALAR_X=sx,
        SCALAR_Y=sy,
        DOUBLE=(dtype == torch.float64),
        FLOAT=dtype.is_floating_point,
        FLAT=flat,
        BLOCK=512,
    )
    return z


def add(a, b, alpha=1, *, out=None):
    return binary(a, b, alpha, out, True)


def mul(a, b, *, out=None):
    return binary(a, b, 1, out, False)


def schema_map():
    return {
        f"{name}.{overload}": fn
        for name, fn in (("add", add), ("mul", mul))
        for overload in ("Tensor", "Scalar", "out", "Scalar_out")
        if overload in getattr(torch.ops.aten, name).overloads()
    }
