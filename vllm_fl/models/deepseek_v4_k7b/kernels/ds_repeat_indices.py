# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Standalone device implementation of aten::repeat_interleave.Tensor with known output size (v2 direct CompiledKernel.run)."""

import torch
import triton
import triton.language as tl
from ds_triton_fast import FastTritonKernel


@triton.jit(debug=True)
def _repeat_index_with_size(
    REPEATS, OUTPUT, count, repeat_stride, size, R: tl.constexpr, O: tl.constexpr
):
    out_pos = tl.program_id(0).to(tl.int64) * O + tl.arange(0, O)
    local_idx = tl.arange(0, R)
    base = tl.full((1,), 0, tl.int64)
    selected = tl.full((O,), 0, tl.int64)
    for block in range(tl.cdiv(count, R)):
        row = block * R + local_idx
        active = row < count
        values = tl.load(
            REPEATS + row.to(tl.int64) * repeat_stride, mask=active, other=0
        ).to(tl.int64)
        tl.device_assert(values >= 0, "repeats cannot be negative")
        ends = base + tl.cumsum(values, 0)
        selected += tl.sum(
            ((ends[None, :] <= out_pos[:, None]) & active[None, :]).to(tl.int32), axis=1
        )
        base += tl.sum(values, axis=0)
    tl.device_assert(base == size, "specified output_size differs from sum of repeats")
    tl.store(OUTPUT + out_pos, selected, mask=out_pos < size)


_LAUNCHER = FastTritonKernel(_repeat_index_with_size, num_warps=4)


def repeat_indices_with_size(repeats, *, output_size):
    if (
        repeats.ndim != 1
        or repeats.dtype not in (torch.int32, torch.int64)
        or repeats.device.type != "cuda"
    ):
        raise ValueError(
            "Expected a one-dimensional device int32 or int64 repeats tensor"
        )
    if output_size < 0 or (repeats.numel() == 0 and output_size != 0):
        raise ValueError("Invalid explicit output_size")
    output = torch.empty((output_size,), device=repeats.device, dtype=repeats.dtype)
    count = repeats.numel()
    if count:
        rstride = repeats.stride(0)
        dev_idx = repeats.device.index
        gx = max(1, (output_size + 63) // 64)
        key = (
            dev_idx,
            repeats.dtype,
            (repeats.data_ptr() & 15) == 0,
            (output.data_ptr() & 15) == 0,
            count == 1,
            (count & 15) == 0,
            rstride == 1,
            (rstride & 15) == 0,
            output_size == 1,
            (output_size & 15) == 0,
        )
        _LAUNCHER.launch(
            dev_idx, gx, 1, 1, key, repeats, output, count, rstride, output_size, 32, 64
        )
    return output
