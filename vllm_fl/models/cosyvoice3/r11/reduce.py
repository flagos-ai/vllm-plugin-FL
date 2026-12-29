# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Direct reductions on the input layouts used for CosyVoice masks and HiFT phase."""

import torch
import triton
import triton.language as tl

from .audio import require


@triton.jit
def cv3_mask_sum(X, Y, N, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, WIDTH)
    v = tl.load(X + row * N + i, i < N, 0)
    tl.store(Y + row, tl.sum(v.to(tl.int32), 0))


def mask_sum(x, dim=None, keepdim=False, *, dtype=None, out=None):
    dims = [dim] if isinstance(dim, int) else list(dim or [])
    require(
        x.is_cuda
        and x.is_contiguous()
        and x.dtype == torch.bool
        and x.ndim in (2, 3)
        and (not dims or dims in ([-1], [x.ndim - 1]))
        and dtype in (None, torch.int32, torch.int64),
        "Unexpected CosyVoice mask reduction " + repr((x.shape, x.dtype, dim)),
    )
    n = x.size(-1) if dims else x.numel()
    shape = x.shape[:-1] if dims else ()
    if keepdim:
        shape = tuple(shape) + (1,) * (x.ndim - len(shape))
    if out is None:
        out = torch.empty(shape, device=x.device, dtype=dtype or torch.int64)
    if not out.numel():
        out.resize_(shape)
    require(
        out.is_contiguous()
        and out.shape == shape
        and out.device == x.device
        and out.dtype in (torch.int64, torch.int32),
        "Unexpected mask sum output",
    )
    if out.is_neg():
        return out.copy_(
            mask_sum(x, dim, keepdim, dtype=dtype, out=torch.empty_like(out))
        )
    if out.numel():
        cv3_mask_sum[(out.numel(),)](
            x, out, n, WIDTH=max(32, triton.next_power_of_2(n))
        )
    return out


@triton.jit
def cv3_hift_phase_scan(X, Y, T, C, XB, XT, XC, YB, YT, YC, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    # Match outer-dimension CUDA scan order and avoid materializing the transposed input.
    for i in range(0, T):
        acc += tl.load(X + b * XB + i * XT + j * XC, j < C, 0.0)
        tl.store(Y + b * YB + i * YT + j * YC, acc, j < C)


@triton.jit
def cv3_index_scan(X, Y, N, XS, YS, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    v = tl.load(X + i * XS, i < N, 0)
    total = tl.cumsum(v, 0)
    tl.store(Y + i * YS, total, i < N)


def scan(x, dim, *, dtype=None, out=None):
    require(
        x.is_cuda and x.dtype in (torch.int32, torch.float32),
        "Expected index or phase input",
    )
    if dtype is None:
        dtype = torch.int64 if x.dtype == torch.int32 else x.dtype
    if out is None:
        out = torch.empty(x.shape, device=x.device, dtype=dtype)
    if out.numel() == 0:
        out.resize_(x.shape)
    require(
        out.device == x.device and out.shape == x.shape and out.dtype == dtype,
        "Unexpected prefix sum output",
    )
    if out.is_neg():
        return out.copy_(scan(x, dim, dtype=dtype, out=torch.empty_like(out)))
    if x.is_neg():
        x = x.resolve_neg()
    if not x.numel():
        return out
    if x.dtype == torch.float32:
        require(
            x.ndim == 3 and dim in (-2, 1) and dtype == torch.float32,
            "Expected [B,T,C] HiFT phase input",
        )
        cv3_hift_phase_scan[(x.size(0), triton.cdiv(x.size(2), 32))](
            x,
            out,
            x.size(1),
            x.size(2),
            *x.stride(),
            *out.stride(),
            BLOCK=32,
            num_warps=1,
        )
    else:
        require(
            x.ndim == 1 and dim in (0, -1) and dtype == torch.int32,
            "Expected a 1D int32 prefix sum " + repr((x.shape, dtype)),
        )
        cv3_index_scan[(1,)](
            x,
            out,
            x.numel(),
            x.stride(0),
            out.stride(0),
            BLOCK=max(32, triton.next_power_of_2(x.numel())),
        )
    return out


CUSTOM = {
    "sum": mask_sum,
    "sum.dim_IntList": mask_sum,
    "sum.out": mask_sum,
    "sum.IntList_out": mask_sum,
    "cumsum": scan,
    "cumsum.out": scan,
}
