# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""C550 sparse KV mapping with stable prefix packing, using the frozen FlagTree runtime."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["table_rows", "table_cols"])
def _compute_global_topk_indices_and_lens_kernel(
    out,
    out_stride: tl.constexpr,
    lengths,
    topk_indices,
    input_stride: tl.constexpr,
    requests,
    blocks,
    table_rows,
    table_cols,
    table_stride: tl.constexpr,
    token_valid,
    block_size: tl.constexpr,
    topk: tl.constexpr,
    tile_size: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    request = tl.load(requests + row)
    request_ok = (
        (request >= 0) & (request < table_rows) & (tl.load(token_valid + row) != 0)
    )
    safe_row = tl.where(request_ok, request, 0).to(tl.int64)
    lane = tl.arange(0, tile_size)
    count = 0
    for start in range(0, topk, tile_size):
        pos = start + lane
        local = tl.load(topk_indices + row * input_stride + pos, pos < topk, other=-1)
        column = local // block_size
        ok = request_ok & (pos < topk) & (local >= 0) & (column < table_cols)
        safe_col = tl.where(ok, column, 0)
        page = tl.load(blocks + safe_row * table_stride + safe_col, ok, other=0)
        slot = page * block_size + local % block_size
        inc = ok.to(tl.int32)
        rank = count + tl.cumsum(inc, axis=0) - inc
        tl.store(out + row * out_stride + rank, slot, mask=ok)
        count += tl.sum(inc, axis=0)
    # The valid prefix and this tail never overlap, including across warps.
    for start in range(0, topk, tile_size):
        pos = start + lane
        tl.store(out + row * out_stride + pos, -1, mask=(pos >= count) & (pos < topk))
    tl.store(lengths + row, count)


def compute_global_topk_indices_and_lens(
    topk_indices,
    token_to_req_indices,
    block_table,
    block_size,
    is_valid_token,
    output_buffers=None,
):
    rows, width = topk_indices.shape
    if output_buffers is None:
        output_buffers = (
            torch.empty_like(topk_indices),
            topk_indices.new_empty((rows,), dtype=torch.int32),
        )
    out, lengths = output_buffers
    if out.shape != topk_indices.shape or lengths.shape != (rows,):
        raise ValueError("unexpected global top-k output shape")
    if rows and width:
        _compute_global_topk_indices_and_lens_kernel[(rows,)](
            out,
            out.stride(0),
            lengths,
            topk_indices,
            topk_indices.stride(0),
            token_to_req_indices,
            block_table,
            block_table.shape[0],
            block_table.shape[1],
            block_table.stride(0),
            is_valid_token,
            block_size,
            width,
            min(1024, triton.next_power_of_2(width)),
            num_warps=4,
        )
    elif rows:
        lengths.zero_()
    return out, lengths
