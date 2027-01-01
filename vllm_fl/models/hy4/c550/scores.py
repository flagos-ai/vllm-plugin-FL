# SPDX-License-Identifier: Apache-2.0
"""Page-aware BF16 indexer kernels and load-balanced decode scheduling."""

import torch
import triton
import triton.language as tl

VIRTUAL_SLOTS = 32 * 104
WORKERS = 4 * 104
TILE = 256
MIN_BATCH = 8


@triton.jit
def hy4_mqa_schedule_metadata(
    lengths,
    schedule,
    active_slots,
    capacity,
    ROWS: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    SLOTS: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
):
    row = tl.arange(0, BLOCK_ROWS)
    length = tl.load(lengths + row * STRIDE, row < ROWS, 0)
    tiles = tl.cdiv(tl.minimum(tl.maximum(length, 0), capacity), 256)
    ends = tl.cumsum(tiles, axis=0)
    total = tl.sum(tiles, axis=0)
    slot = tl.program_id(0) * BLOCK_SLOTS + tl.arange(0, BLOCK_SLOTS)
    work = slot * (total // SLOTS) + tl.minimum(slot, total % SLOTS)
    previous = (work[:, None] >= ends[None, :]) & (row[None, :] < ROWS)
    owner = tl.sum(previous.to(tl.int32), axis=1)
    before = tl.sum(tl.where(previous, tiles[None, :], 0), axis=1)
    offset = tl.where(owner < ROWS, work - before, 0)
    tl.store(schedule + 2 * slot, owner, slot <= SLOTS)
    tl.store(schedule + 2 * slot + 1, offset, slot <= SLOTS)
    if tl.program_id(0) == 0:
        tl.store(active_slots, tl.minimum(total, SLOTS))


PAGE = 64
WIDTH = 128
HEADS = 32


@triton.jit
def _mask_selected(
    Scores,
    Indices,
    Starts,
    columns,
    score_row,
    score_col,
    index_row,
    index_col,
    start_stride,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    dest = Indices + row * index_row + lane * index_col
    index = tl.load(dest)
    col = index.to(tl.int64)
    if Starts is not None:
        col += tl.load(Starts + row * start_stride)
    valid = (index >= 0) & (col >= 0) & (col < columns)
    score = tl.load(Scores + row * score_row + col * score_col, mask=valid, other=0.0)
    tl.store(dest, -1, mask=valid & (score == -float("inf")))


def mask_selected(logits, indices, starts):
    """Compatibility path for 2048-column HY4 selectors without built-in masking."""
    _mask_selected[(8, indices.shape[0])](
        logits,
        indices,
        starts,
        logits.shape[1],
        *logits.stride(),
        *indices.stride(),
        0 if starts is None else starts.stride(0),
        BLOCK=256,
        num_warps=4,
    )


@triton.jit
def hy4_bf16_indexer_k_cache(
    Keys,
    Slots,
    Cache,
    count,
    physical_pages,
    stride_key,
    stride_page,
    stride_pos,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    feature = tl.arange(0, 128)
    slots = tl.load(Slots + rows, rows < count, -1)
    valid = (rows < count) & (slots >= 0) & (slots < physical_pages * 64)
    keys = tl.load(
        Keys + rows[:, None] * stride_key + feature[None, :], valid[:, None], 0
    )
    dst = (slots // 64) * stride_page + (slots % 64) * stride_pos
    tl.store(Cache + dst[:, None] + feature[None, :], keys, valid[:, None])


@triton.jit
def hy4_bf16_indexer_gather(
    Cache,
    Pages,
    Prefix,
    Keys,
    total,
    requests,
    physical_pages,
    logical_pages,
    stride_table,
    stride_page,
    stride_pos,
    SEARCH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    left = tl.full((BLOCK,), 0, tl.int32)
    right = tl.full((BLOCK,), requests + 1, tl.int32)
    for _ in tl.static_range(SEARCH):
        mid = (left + right) // 2
        offset = tl.load(Prefix + mid, mid <= requests, 2147483647)
        earlier = offset <= token
        left = tl.where(earlier, mid + 1, left)
        right = tl.where(earlier, right, mid)
    row = tl.minimum(tl.maximum(left - 1, 0), requests - 1)
    valid = token < total
    start = tl.load(Prefix + row, valid, 0)
    pos = tl.maximum(token - start, 0)
    lp = tl.minimum(pos // 64, logical_pages - 1)
    pp = tl.load(Pages + row * stride_table + lp, valid, 0)
    pp = tl.minimum(tl.maximum(pp, 0), physical_pages - 1).to(tl.int64)
    feature = tl.arange(0, 128)
    offset = pp * stride_page + (pos % 64) * stride_pos
    keys = tl.load(Cache + offset[:, None] + feature[None, :], valid[:, None], 0)
    tl.store(Keys + token[:, None] * 128 + feature[None, :], keys, valid[:, None])


@triton.jit
def hy4_bf16_prefill_logits(
    Q,
    K,
    W,
    Starts,
    Ends,
    Out,
    rows,
    cols,
    stride_q,
    stride_w,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.program_id(1) * COLS + tl.arange(0, COLS)
    feature = tl.arange(0, 128)
    start = tl.load(Starts + row, row < rows, 0)
    end = tl.load(Ends + row, row < rows, 0)
    valid = (row[:, None] < rows) & (col[None, :] < cols)
    usable = valid & (col[None, :] >= start[:, None]) & (col[None, :] < end[:, None])
    result = tl.zeros((ROWS, COLS), tl.float32)
    if tl.sum(tl.sum(usable.to(tl.int32), axis=0), axis=0) > 0:
        key = tl.load(K + col[:, None] * 128 + feature[None, :], col[:, None] < cols, 0)
        for h_start in range(0, 32, HEAD_BLOCK):
            head = h_start + tl.arange(0, HEAD_BLOCK)
            query = tl.load(
                Q
                + row[:, None, None] * stride_q
                + head[None, :, None] * 128
                + feature[None, None, :],
                row[:, None, None] < rows,
                0,
            )
            weights = tl.load(
                W + row[:, None] * stride_w + head[None, :], row[:, None] < rows, 0
            )
            dot = tl.dot(tl.reshape(query, (ROWS * HEAD_BLOCK, 128)), tl.trans(key))
            weighted = tl.maximum(dot, 0.0) * tl.reshape(
                weights, (ROWS * HEAD_BLOCK, 1)
            )
            result += tl.sum(tl.reshape(weighted, (ROWS, HEAD_BLOCK, COLS)), axis=1)
    tl.store(
        Out + row[:, None] * cols + col[None, :],
        tl.where(usable, result, -float("inf")),
        valid,
    )


@triton.jit
def _decode_range(
    Q,
    Cache,
    W,
    Pages,
    Out,
    row,
    first,
    last,
    length,
    out_cols,
    physical_pages,
    logical_pages,
    stride_table,
    stride_page,
    stride_pos,
    stride_q,
    stride_w,
):
    head = tl.arange(0, 32)
    feature = tl.arange(0, 128)
    query = tl.load(Q + row * stride_q + head[:, None] * 128 + feature[None, :])
    weights = tl.load(W + row * stride_w + head)
    lane = tl.arange(0, 64)
    for logical in range(first, last):
        table_index = tl.minimum(logical, logical_pages - 1)
        physical = tl.load(Pages + row * stride_table + table_index)
        physical = tl.minimum(tl.maximum(physical, 0), physical_pages - 1).to(tl.int64)
        pos = logical * 64 + lane
        keys = tl.load(
            Cache
            + physical * stride_page
            + lane[:, None] * stride_pos
            + feature[None, :],
            pos[:, None] < length,
            0,
        )
        dot = tl.dot(query, tl.trans(keys))
        result = tl.sum(tl.maximum(dot, 0.0) * weights[:, None], axis=0)
        tl.store(Out + row * out_cols + pos, result, pos < length)


@triton.jit
def hy4_bf16_decode_logits(
    Q,
    Cache,
    W,
    Pages,
    Length,
    Out,
    out_cols,
    physical_pages,
    logical_pages,
    stride_table,
    stride_page,
    stride_pos,
    stride_q,
    stride_w,
    stride_len,
):
    row = tl.program_id(1)
    start = tl.program_id(0) * 4
    length = tl.minimum(tl.maximum(tl.load(Length + row * stride_len), 0), out_cols)
    end = tl.minimum(start + 4, tl.cdiv(length, 64))
    if start < end:
        _decode_range(
            Q,
            Cache,
            W,
            Pages,
            Out,
            row,
            start,
            end,
            length,
            out_cols,
            physical_pages,
            logical_pages,
            stride_table,
            stride_page,
            stride_pos,
            stride_q,
            stride_w,
        )


@triton.jit
def hy4_bf16_scheduled_decode_logits(
    Q,
    Cache,
    W,
    Pages,
    Length,
    Schedule,
    Active,
    Out,
    out_cols,
    physical_pages,
    logical_pages,
    stride_table,
    stride_page,
    stride_pos,
    stride_q,
    stride_w,
    stride_len,
    ROWS: tl.constexpr,
    WORKERS: tl.constexpr,
):
    worker = tl.program_id(0)
    count = tl.load(Active)
    start = worker * count // WORKERS
    stop = (worker + 1) * count // WORKERS
    if start < stop:
        row = tl.load(Schedule + start * 2)
        first = tl.load(Schedule + start * 2 + 1)
        end_row = tl.load(Schedule + stop * 2)
        end_tile = tl.load(Schedule + stop * 2 + 1)
        while (row < end_row) | ((row == end_row) & (first < end_tile)):
            length = tl.minimum(
                tl.maximum(tl.load(Length + row * stride_len, row < ROWS, 0), 0),
                out_cols,
            )
            last = tl.cdiv(length, 256)
            last = tl.where(row == end_row, tl.minimum(last, end_tile), last)
            if first < last:
                _decode_range(
                    Q,
                    Cache,
                    W,
                    Pages,
                    Out,
                    row,
                    first * 4,
                    tl.minimum(last * 4, tl.cdiv(length, 64)),
                    length,
                    out_cols,
                    physical_pages,
                    logical_pages,
                    stride_table,
                    stride_page,
                    stride_pos,
                    stride_q,
                    stride_w,
                )
            row += 1
            first = 0


def normalize_cache(cache):
    if cache.ndim == 4 and cache.shape[2] == 1:
        cache = cache.squeeze(2)
    if (
        cache.dtype != torch.bfloat16
        or cache.ndim != 3
        or cache.shape[1:] != (PAGE, WIDTH)
        or not cache.shape[0]
        or cache.stride(-1) != 1
    ):
        raise ValueError("HY4 requires a real BF16 [pages, 64, 128] cache")
    return cache


def write_keys(keys, cache, slots):
    if not slots.numel():
        return
    if (
        keys.dtype != torch.bfloat16
        or keys.shape != (slots.numel(), WIDTH)
        or keys.stride(1) != 1
        or slots.dtype != torch.int64
        or not slots.is_contiguous()
    ):
        raise ValueError("HY4 expects BF16 keys and a contiguous int64 slot mapping")
    cache = normalize_cache(cache)
    hy4_bf16_indexer_k_cache[(triton.cdiv(slots.numel(), 4),)](
        keys,
        slots,
        cache,
        slots.numel(),
        cache.shape[0],
        keys.stride(0),
        cache.stride(0),
        cache.stride(1),
        4,
        num_warps=4,
    )


def gather_keys(cache, pages, prefix, count):
    cache = normalize_cache(cache)
    requests, logical = pages.shape
    if (
        not requests
        or not logical
        or pages.stride(1) != 1
        or pages.dtype != torch.int32
        or prefix.shape != (requests + 1,)
        or prefix.dtype != torch.int32
        or not prefix.is_contiguous()
    ):
        raise ValueError(
            "HY4 BF16 prefill expects int32 request prefixes and page tables"
        )
    keys = torch.empty((count, WIDTH), dtype=torch.bfloat16, device=cache.device)
    if count:
        hy4_bf16_indexer_gather[(triton.cdiv(count, 8),)](
            cache,
            pages,
            prefix,
            keys,
            count,
            requests,
            cache.shape[0],
            logical,
            pages.stride(0),
            cache.stride(0),
            cache.stride(1),
            (requests + 1).bit_length(),
            8,
            num_warps=4,
        )
    return keys


def prefill_logits(q, keys, weights, starts, ends):
    q_rows, cols = q.shape[0], keys.shape[0]
    validate_query(q, weights)
    if (
        keys.dtype != torch.bfloat16
        or keys.shape != (cols, WIDTH)
        or not keys.is_contiguous()
        or any(
            v.shape != (q_rows,) or v.dtype != torch.int32 or not v.is_contiguous()
            for v in (starts, ends)
        )
    ):
        raise ValueError(
            "HY4 prefill score requires BF16 keys and contiguous int32 ranges"
        )
    out = torch.empty((q_rows, cols), dtype=torch.float32, device=q.device)
    if q_rows and cols:
        hy4_bf16_prefill_logits[(triton.cdiv(q_rows, 4), triton.cdiv(cols, 64))](
            q,
            keys,
            weights,
            starts,
            ends,
            out,
            q_rows,
            cols,
            q.stride(0),
            weights.stride(0),
            4,
            64,
            8,
            num_warps=4,
        )
    return out


def validate_query(q, weights):
    if (
        q.ndim != 3
        or q.shape[1:] != (HEADS, WIDTH)
        or q.dtype != torch.bfloat16
        or q.stride()[1:] != (WIDTH, 1)
        or weights.shape != q.shape[:2]
        or weights.dtype != torch.float32
        or weights.stride(-1) != 1
    ):
        raise ValueError(
            "HY4 BF16 score expects [M,32,128] BF16 queries and FP32 head weights"
        )


def decode_logits(q, cache, weights, lengths, pages, max_len):
    validate_query(q, weights)
    cache = normalize_cache(cache)
    rows = q.shape[0]
    if (
        lengths.dtype != torch.int32
        or lengths.shape not in ((rows,), (rows, 1))
        or pages.ndim != 2
        or pages.shape[0] != rows
        or not pages.shape[1]
        or pages.dtype != torch.int32
        or pages.stride(1) != 1
    ):
        raise ValueError(
            "HY4 BF16 decode expects single-token int32 lengths and page tables"
        )
    out = torch.full(
        (rows, max_len), -float("inf"), dtype=torch.float32, device=q.device
    )
    capacity = min(max_len, pages.shape[1] * PAGE)
    if not rows:
        return out
    common = (
        max_len,
        cache.shape[0],
        pages.shape[1],
        pages.stride(0),
        cache.stride(0),
        cache.stride(1),
        q.stride(0),
        weights.stride(0),
        lengths.stride(0),
    )
    if rows < MIN_BATCH or capacity <= 8192:
        hy4_bf16_decode_logits[(triton.cdiv(max_len, TILE), rows)](
            q,
            cache,
            weights,
            pages,
            lengths,
            out,
            *common,
            num_warps=4,
        )
    else:
        slots = VIRTUAL_SLOTS
        metadata = torch.empty((slots + 1, 2), dtype=torch.int32, device=q.device)
        active = torch.empty((), dtype=torch.int32, device=q.device)
        hy4_mqa_schedule_metadata[(triton.cdiv(slots + 1, 64),)](
            lengths,
            metadata,
            active,
            max_len,
            rows,
            lengths.stride(0),
            triton.next_power_of_2(rows),
            slots,
            64,
            num_warps=4,
        )
        workers = min(WORKERS, rows * triton.cdiv(capacity, 2048))
        hy4_bf16_scheduled_decode_logits[(workers,)](
            q,
            cache,
            weights,
            pages,
            lengths,
            metadata,
            active,
            out,
            *common,
            rows,
            workers,
            num_warps=4,
        )
    return out


def paged_scores(
    q, cache, weights, lengths, table, schedule, maximum, *, clean_logits=True
):
    # Keep the public provider ABI so the startup numerical check exercises
    # exactly the implementation used by single-token decode.
    return decode_logits(
        q[:, 0].contiguous(), cache, weights.contiguous(), lengths, table, maximum
    )
