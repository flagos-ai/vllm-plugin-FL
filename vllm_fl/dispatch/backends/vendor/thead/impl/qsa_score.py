# Copyright (c) 2026 BAAI. All rights reserved.
"""Paged BF16 QSA scores for the T-Head four-head indexer."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _load_keys(
    cache, table, request, max_visible, columns, dims, num_columns, num_pages,
    stride_cache_block, stride_cache_token, stride_cache_dim,
    stride_table_req, stride_table_page,
    PAGE_SIZE: tl.constexpr, TABLE_WIDTH: tl.constexpr,
):
    page = columns // PAGE_SIZE
    covered = (columns < num_columns) & (columns < max_visible) & (page < TABLE_WIDTH)
    physical = tl.load(
        table + request * stride_table_req + tl.minimum(page, TABLE_WIDTH - 1) * stride_table_page,
        mask=covered, other=-1,
    )
    valid = covered & (physical >= 0) & (physical < num_pages)
    keys = tl.load(
        cache + tl.maximum(physical[None, :], 0).to(tl.int64) * stride_cache_block
        + (columns[None, :] % PAGE_SIZE) * stride_cache_token + dims[:, None] * stride_cache_dim,
        mask=valid[None, :], other=0,
    )
    return keys, valid


@triton.jit
def _paged_grouped_scores(
    q, cache, table, requests, positions, lengths, visible_ptr, scores,
    sr, sh, sd, skb, skt, skd, strq, stp, ss,
    rows, columns, pages, num_requests, divisor,
    PAGE: tl.constexpr, TABLE_WIDTH: tl.constexpr, RATIO: tl.constexpr,
    BLOCK_N: tl.constexpr, GROUP: tl.constexpr,
):
    first_row = tl.program_id(0) * GROUP
    tile = tl.program_id(1)
    row_offsets = tl.arange(0, GROUP)
    batch_rows = first_row + row_offsets
    active = batch_rows < rows
    req = tl.load(requests + batch_rows, mask=active, other=-1)
    valid_req = active & (req >= 0) & (req < num_requests)
    position = tl.load(positions + batch_rows, mask=active, other=-1)
    seq = tl.load(lengths + req, mask=valid_req, other=0)
    visible = tl.minimum((position + 1) // RATIO, seq // RATIO)
    if tile == 0:
        tl.store(visible_ptr + batch_rows, visible, mask=active)
    start = tile * BLOCK_N
    cols = start + tl.arange(0, BLOCK_N)
    dim = tl.arange(0, 128)
    max_visible = tl.max(tl.where(valid_req, visible, 0), 0)
    if start >= max_visible:
        tl.store(
            scores + batch_rows[:, None] * ss + cols[None, :], -float("inf"),
            mask=active[:, None] & (cols[None, :] < columns),
        )
    else:
        min_req = tl.min(tl.where(valid_req, req, 0x7fffffff), 0)
        max_req = tl.max(tl.where(valid_req, req, -1), 0)
        heads = tl.arange(0, 16)
        if GROUP == 4 and min_req == max_req:
            keys, valid = _load_keys(
                cache, table, min_req, max_visible, cols, dim, columns, pages,
                skb, skt, skd, strq, stp, PAGE, TABLE_WIDTH,
            )
            query_rows = first_row + heads // 4
            query_req = tl.load(requests + query_rows, mask=query_rows < rows, other=-1)
            query = tl.load(
                q + query_rows[:, None] * sr + (heads[:, None] % 4) * sh + dim[None, :] * sd,
                mask=(query_rows[:, None] < rows) & (query_req[:, None] == min_req), other=0,
            )
            dots = tl.dot(query, keys)
            score = tl.sum(tl.reshape(tl.maximum(dots, 0.), (4, 4, BLOCK_N)), 1) / divisor
            row_valid = valid_req[:, None] & (cols[None, :] < visible[:, None]) & valid[None, :]
            tl.store(
                scores + batch_rows[:, None] * ss + cols[None, :],
                tl.where(row_valid, score, -float("inf")),
                mask=active[:, None] & (cols[None, :] < columns),
            )
        else:
            # A tile crossing a request boundary uses that row's own page table.
            for row_offset in range(GROUP):
                row = first_row + row_offset
                if row < rows:
                    request = tl.load(requests + row)
                    out = scores + row * ss + cols
                    if request < 0 or request >= num_requests:
                        tl.store(out, -float("inf"), mask=cols < columns)
                    else:
                        length = tl.load(lengths + request)
                        pos = tl.load(positions + row)
                        limit = tl.minimum((pos + 1) // RATIO, length // RATIO)
                        if start >= limit:
                            tl.store(out, -float("inf"), mask=cols < columns)
                        else:
                            keys, valid = _load_keys(
                                cache, table, request, limit, cols, dim, columns, pages,
                                skb, skt, skd, strq, stp, PAGE, TABLE_WIDTH,
                            )
                            query = tl.load(
                                q + row * sr + heads[:, None] * sh + dim[None, :] * sd,
                                mask=heads[:, None] < 4, other=0,
                            )
                            dots = tl.dot(query, keys)
                            score = tl.sum(tl.maximum(dots, 0.), 0) / divisor
                            tl.store(out, tl.where(valid, score, -float("inf")), mask=cols < columns)


def launch_scores(q, cache, table, requests, positions, lengths, ratio, *,
                  block_n, group, num_columns=None, score_scale=None):
    rows = q.shape[0]
    columns = table.shape[1] * cache.shape[1] if num_columns is None else num_columns
    scores = torch.empty((rows, columns), dtype=torch.float32, device=q.device)
    visible = torch.empty((rows,), dtype=torch.int32, device=q.device)
    if not rows or not columns:
        return scores, visible
    _paged_grouped_scores[(triton.cdiv(rows, group), triton.cdiv(columns, block_n))](
        q, cache, table, requests, positions, lengths, visible, scores,
        *q.stride(), cache.stride(0), cache.stride(1), cache.stride(3),
        *table.stride(), scores.stride(0), rows, columns, cache.shape[0], table.shape[0],
        math.sqrt(128) if score_scale is None else float(score_scale),
        PAGE=cache.shape[1], TABLE_WIDTH=table.shape[1], RATIO=ratio,
        BLOCK_N=block_n, GROUP=group, num_warps=4, num_stages=2,
    )
    return scores, visible


def qsa_mqa_paged(q, cache, table, requests, positions, lengths, ratio):
    """Use the T-Head dot specialization for the model's BF16 indexer."""
    rows = q.shape[0]
    if (
        q.is_cuda
        and rows >= 8
        and q.shape[1:] == (4, 128)
        and q.dtype == cache.dtype == torch.bfloat16
    ):
        columns = table.shape[1] * cache.shape[1]
        return launch_scores(
            q, cache, table, requests, positions, lengths, ratio,
            block_n=128 if columns >= 4096 else 64,
            group=4 if rows >= 32 else 1,
        )

    from flaggems_vllm.ops.qwen4 import qsa_mqa_paged as reference

    return reference(q, cache, table, requests, positions, lengths, ratio)
