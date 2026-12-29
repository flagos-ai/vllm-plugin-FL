# SPDX-License-Identifier: Apache-2.0
"""Copy unequal TP query shards directly into their original row order."""

import triton
import triton.language as tl


@triton.jit
def _restore_interleaved_rows(
    source,
    output,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // WIDTH
    rank = row % WORLD
    src_row = rank * (ROWS // WORLD) + tl.minimum(rank, ROWS % WORLD) + row // WORLD
    value = tl.load(source + src_row * WIDTH + i % WIDTH, i < ROWS * WIDTH, other=0)
    tl.store(output + i, value, i < ROWS * WIDTH)


def restore_indices(source, output, world):
    rows, width = output.shape
    _restore_interleaved_rows[(triton.cdiv(rows * width, 512),)](
        source,
        output,
        rows,
        width,
        world,
        512,
        num_warps=4,
    )
