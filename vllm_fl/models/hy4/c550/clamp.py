# SPDX-License-Identifier: Apache-2.0
"""Fixed launch for the packed HY4 W1 result, before W2 quantization."""

import torch
import triton
import triton.language as tl
from flaggems_vllm.ops.silu_and_mul_with_clamp import (
    _normalize_limit,
    _silu_clamp_value,
)


@triton.jit
def _packed_clamp(GateUp, Out, limit, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    start = row * (2 * WIDTH) + col
    valid = col < WIDTH
    gate = tl.load(GateUp + start, valid, 0.0).to(tl.float32)
    up = tl.load(GateUp + start + WIDTH, valid, 0.0).to(tl.float32)
    tl.store(Out + row * WIDTH + col, _silu_clamp_value(gate, up, limit), valid)


def packed_clamp(gate_up, limit):
    """Keep the pinned provider's math and storage rounding without tuning on M."""
    rows, width = gate_up.shape
    if not gate_up.is_contiguous() or width % 2 or not width:
        raise ValueError("Expected the contiguous W1 [gate, up] matrix")
    width //= 2
    out = gate_up.new_empty((rows, width))
    if rows:
        # The provider's generic 2-D tuner keys on the total element count.
        # A new batch size during serving can otherwise allocate a benchmark
        # buffer after the KV cache has already been reserved.
        block = min(1024, triton.next_power_of_2(width))
        with torch.cuda.device(gate_up.device):
            _packed_clamp[(rows, triton.cdiv(width, block))](
                gate_up,
                out,
                _normalize_limit(gate_up, limit),
                width,
                block,
                num_warps=4,
            )
    return out
