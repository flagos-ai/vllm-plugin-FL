# SPDX-License-Identifier: Apache-2.0
"""TP-local vocabulary lookup and strided KV normalization."""

import torch
import triton
import triton.language as tl


@triton.jit
def hy4_sharded_embedding_rows_kernel(
    IDS,
    W,
    OUT,
    N,
    WIDTH: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    ORG_START: tl.constexpr,
    ORG_END: tl.constexpr,
    ADDED_START: tl.constexpr,
    ADDED_END: tl.constexpr,
    ADDED_OFFSET: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * COLS + tl.arange(0, COLS)
    token = tl.load(IDS + rows, mask=rows < N, other=0).to(tl.int64)
    original = (token >= ORG_START) & (token < ORG_END)
    added = (token >= ADDED_START) & (token < ADDED_END)
    valid = (original | added) & (rows < N)
    offset = tl.where(original, ORG_START, 0).to(tl.int64) + tl.where(
        added, ADDED_OFFSET, 0
    ).to(tl.int64)
    local = tl.where(valid, token - offset, 0)
    values = tl.load(
        W + local[:, None] * ROW_STRIDE + cols[None, :],
        mask=valid[:, None] & (cols[None, :] < WIDTH),
        other=0,
    )
    tl.store(
        OUT + rows[:, None] * WIDTH + cols[None, :],
        values,
        mask=(rows[:, None] < N) & (cols[None, :] < WIDTH),
    )


def lookup(weight, ids, shard):
    n = ids.numel()
    width = weight.shape[1]
    result = weight.new_empty((*ids.shape, width))
    offset = (
        shard.added_vocab_start_index
        - (shard.org_vocab_end_index - shard.org_vocab_start_index)
        - shard.num_org_vocab_padding
    )
    rows, cols = 4, 512
    with torch.cuda.device(ids.device):
        hy4_sharded_embedding_rows_kernel[
            (triton.cdiv(n, rows), triton.cdiv(width, cols))
        ](
            ids,
            weight,
            result,
            n,
            width,
            weight.stride(0),
            shard.org_vocab_start_index,
            shard.org_vocab_end_index,
            shard.added_vocab_start_index,
            shard.added_vocab_end_index,
            offset,
            rows,
            cols,
            num_warps=4,
        )
    return result


@triton.jit
def hy4_strided_kv_rms_norm_512(X, W, Y, M, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    columns = tl.arange(0, 512)
    active = rows[:, None] < M
    values = tl.load(
        X + rows[:, None] * 576 + columns[None, :], mask=active, other=0
    ).to(tl.float32)
    mean_square = tl.sum(values * values, axis=1) / 512.0
    inverse = 1.0 / tl.sqrt(mean_square + 1.0e-5)
    normalized_bf16 = (values * inverse[:, None]).to(tl.bfloat16)
    weights = tl.load(W + columns)
    tl.store(
        Y + rows[:, None] * 512 + columns[None, :],
        normalized_bf16 * weights[None, :],
        mask=active,
    )


def strided_rms(x, weight, *, rows=1, warps=4):
    output = torch.empty(tuple(x.shape), device=x.device, dtype=x.dtype)
    hy4_strided_kv_rms_norm_512[(triton.cdiv(x.shape[0], rows),)](
        x,
        weight,
        output,
        x.shape[0],
        ROWS=rows,
        num_warps=warps,
    )
    return output
