# SPDX-License-Identifier: Apache-2.0
"""BF16 row scaling and fused dense/shared SwiGLU + symmetric INT8."""

import torch
import triton
import triton.language as tl
from triton.language import core
from triton.language.extra import libdevice


@core.extern
def _mxc_rcp(value, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [value],
        {(core.float32,): ("llvm.mxc.rcp.f32", core.float32)},
        is_pure=True,
        _semantic=_semantic,
    )


@triton.jit
def hy4_dynamic_symmetric_int8_kernel(
    X,
    Q,
    S,
    N: tl.constexpr,
    XS0,
    XS1: tl.constexpr,
    QS0,
    QS1: tl.constexpr,
    SS0,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    valid = columns < N
    values = tl.load(X + row * XS0 + columns * XS1, mask=valid, other=0).to(tl.float32)
    maximum = tl.max(tl.abs(values), axis=0)
    # MACA's __fdividef rescales a subnormal denominator and uses the device
    # approximate reciprocal. FlagTree's libdevice.fast_dividef lowers to fdiv.
    adjust = tl.where(maximum < 1.1754943508222875e-38, 16777216.0, 1.0)
    multiplier = tl.where(
        maximum > 0, _mxc_rcp(maximum * adjust) * (127.0 * adjust), 0.0
    )
    # The native symmetric converter saturates overflow to signed +/-127.
    # In an extremely small row the inverse scale can overflow while scale
    # itself is a valid subnormal. A zero input still quantizes to zero.
    scaled = tl.where(values == 0, 0.0, values * multiplier)
    quantized = libdevice.rint(tl.minimum(127.0, tl.maximum(-127.0, scaled))).to(
        tl.int8
    )
    tl.store(Q + row * QS0 + columns * QS1, quantized, mask=valid)
    tl.store(S + row * SS0, maximum * _mxc_rcp(tl.full((), 127, tl.float32)))


def quantize(result, input, scale):
    rows, cols = input.shape
    if rows:
        return hy4_dynamic_symmetric_int8_kernel[(rows,)](
            input,
            result,
            scale,
            cols,
            *input.stride(),
            *result.stride(),
            scale.stride(0),
            BLOCK=triton.next_power_of_2(cols),
            num_warps=4 if cols <= 1024 else 8,
        )


@triton.jit
def hy4_silu_dynamic_int8_kernel(
    GATE_UP, Q, SCALE, K: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    valid = columns < K
    gate = tl.load(GATE_UP + row * 2 * K + columns, mask=valid, other=0).to(tl.float32)
    up = tl.load(GATE_UP + row * 2 * K + K + columns, mask=valid, other=0).to(
        tl.float32
    )
    # Preserve the binding between the original FP32 activation and BF16 storage.
    values = (tl.fdiv(gate, 1.0 + tl.exp(-gate)) * up).to(tl.bfloat16).to(tl.float32)
    maximum = tl.max(tl.abs(values), axis=0)
    adjust = tl.where(maximum < 1.1754943508222875e-38, 16777216.0, 1.0)
    multiplier = tl.where(
        maximum > 0, _mxc_rcp(maximum * adjust) * (127.0 * adjust), 0.0
    )
    scaled = tl.where(values == 0, 0.0, values * multiplier)
    quantized = libdevice.rint(tl.minimum(127.0, tl.maximum(-127.0, scaled))).to(
        tl.int8
    )
    tl.store(Q + row * K + columns, quantized, mask=valid)
    tl.store(SCALE + row, maximum * _mxc_rcp(tl.full((), 127, tl.float32)))


def fuse(gate_up):
    rows, double_width = gate_up.shape
    width = double_width // 2
    output = torch.empty((rows, width), device=gate_up.device, dtype=torch.int8)
    scale = torch.empty((rows, 1), device=gate_up.device, dtype=torch.float32)
    hy4_silu_dynamic_int8_kernel[(rows,)](
        gate_up,
        output,
        scale,
        width,
        BLOCK=triton.next_power_of_2(width),
        num_warps=4 if width <= 1024 else 8,
        enable_fp_fusion=False,
    )
    return output, scale


def dynamic(x):
    codes = torch.empty_like(x, dtype=torch.int8, memory_format=torch.contiguous_format)
    scales = torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)
    quantize(codes, x, scales)
    return codes, scales
