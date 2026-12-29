# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""HiFT ISTFT overlap-add along the time dimension, including zero-stride windows."""

import torch
import triton
import triton.language as tl

from .audio import require


@triton.jit
def cv3_overlap_add(
    G, Y, N, F, S0, S1, S2, SIZE: tl.constexpr, STEP: tl.constexpr, BLOCK: tl.constexpr
):
    b = tl.program_id(1)
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    s = tl.full((BLOCK,), 0.0, tl.float32)
    for k in tl.static_range(0, (SIZE + STEP - 1) // STEP):
        frame = pos // STEP - ((SIZE + STEP - 1) // STEP - 1) + k
        elem = pos - frame * STEP
        valid = (pos < N) & (frame >= 0) & (frame < F) & (elem < SIZE)
        s += tl.load(G + b * S0 + frame * S1 + elem * S2, mask=valid, other=0.0)
    tl.store(Y + b * N + pos, s, pos < N)


def overlap(grad_in, input_sizes, dim, size, step):
    x = grad_in.resolve_neg() if grad_in.is_neg() else grad_in
    require(
        len(input_sizes) == 2
        and dim in (-1, 1)
        and x.is_cuda
        and x.ndim == 3
        and x.dtype == torch.float32
        and 0 < step <= size <= 64,
        "Expected FP32 HiFT windows",
    )
    b, n = input_sizes
    f = (n - size) // step + 1
    require(x.shape == (b, f, size) and f > 0, "Invalid HiFT overlap geometry")
    y = torch.empty((b, n), device=x.device, dtype=x.dtype)
    if y.numel():
        cv3_overlap_add[(triton.cdiv(n, 256), b)](
            x, y, n, f, *x.stride(), SIZE=size, STEP=step, BLOCK=256
        )
    return y
