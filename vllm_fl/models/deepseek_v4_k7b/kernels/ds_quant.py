# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""C550 symmetric dynamic INT8, preserving the MACA reference's rounding (v2 direct CompiledKernel.run)."""

import triton
import triton.language as tl
from ds_triton_fast import FastTritonKernel
from triton.language import core
from triton.language.extra import libdevice


@core.extern
def _maca_rcp(value, _semantic=None):
    # Same audited device reciprocal as the HY4 R3 C550 implementation.
    return core.extern_elementwise(
        "",
        "",
        [value],
        {(core.float32,): ("llvm.mxc.rcp.f32", core.float32)},
        is_pure=True,
        _semantic=_semantic,
    )


@triton.jit
def _quantize(x, multiplier):
    scaled = tl.where(x == 0, 0.0, x * multiplier)
    return libdevice.rint(tl.minimum(127.0, tl.maximum(-127.0, scaled))).to(tl.int8)


@triton.jit
def dsv4_maca_symmetric_int8_kernel(
    X, Q, S, WIDTH: tl.constexpr, BLOCK: tl.constexpr, FAST_RCP: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    ix = tl.arange(0, BLOCK)
    base = row * WIDTH
    if WIDTH <= BLOCK:
        values = tl.load(X + base + ix, mask=ix < WIDTH, other=0).to(tl.float32)
        maximum = tl.max(tl.abs(values), axis=0)
    else:
        partial = tl.full((BLOCK,), 0, tl.float32)
        for start in range(0, WIDTH, BLOCK):
            chunk = tl.load(X + base + start + ix, mask=start + ix < WIDTH, other=0).to(
                tl.float32
            )
            partial = tl.maximum(partial, tl.abs(chunk))
        maximum = tl.max(partial, axis=0)
    adjust = tl.where(maximum < 1.1754943508222875e-38, 16777216.0, 1.0)
    if FAST_RCP:
        multiplier = tl.where(
            maximum > 0, _maca_rcp(maximum * adjust) * (127.0 * adjust), 0.0
        )
    else:
        multiplier = tl.where(maximum > 0, tl.div_rn(127.0, maximum), 0.0)
    if FAST_RCP:
        scale = maximum * _maca_rcp(tl.full((), 127, tl.float32))
    else:
        scale = tl.div_rn(maximum, 127.0)
    tl.store(S + row, scale)
    if WIDTH <= BLOCK:
        tl.store(Q + base + ix, _quantize(values, multiplier), mask=ix < WIDTH)
    else:
        for start in range(0, WIDTH, BLOCK):
            chunk = tl.load(X + base + start + ix, mask=start + ix < WIDTH, other=0).to(
                tl.float32
            )
            tl.store(
                Q + base + start + ix,
                _quantize(chunk, multiplier),
                mask=start + ix < WIDTH,
            )


_LAUNCHERS = {}


def _get_launcher(warps):
    ln = _LAUNCHERS.get(warps)
    if ln is None:
        ln = FastTritonKernel(dsv4_maca_symmetric_int8_kernel, num_warps=warps)
        _LAUNCHERS[warps] = ln
    return ln


def quantize_symmetric(result, input, scale):
    width = input.shape[-1]
    rows = input.numel() // width
    block = min(8192, triton.next_power_of_2(width))
    warps = 2 if block <= 512 else (4 if block <= 1024 else 8)
    fast_rcp = width % 8 == 0 and width <= 8192
    dev_idx = input.device.index
    key = (
        dev_idx,
        input.dtype,
        result.dtype,
        scale.dtype,
        width,
        block,
        fast_rcp,
        (input.data_ptr() & 15) == 0,
        (result.data_ptr() & 15) == 0,
        (scale.data_ptr() & 15) == 0,
    )
    _get_launcher(warps).launch(
        dev_idx,
        rows,
        1,
        1,
        key,
        input,
        result,
        scale,
        width,
        block,
        fast_rcp,
    )
