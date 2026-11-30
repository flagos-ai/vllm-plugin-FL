import torch
import triton
import triton.language as tl


@triton.jit
def _attention_partial(
    query,
    key,
    value,
    query_starts,
    key_starts,
    output,
    lse,
    query_token_stride: tl.constexpr,
    query_head_stride: tl.constexpr,
    key_token_stride: tl.constexpr,
    key_head_stride: tl.constexpr,
    value_token_stride: tl.constexpr,
    value_head_stride: tl.constexpr,
    query_column_stride: tl.constexpr,
    key_column_stride: tl.constexpr,
    value_column_stride: tl.constexpr,
    heads: tl.constexpr,
    query_dim: tl.constexpr,
    value_dim: tl.constexpr,
    total_queries: tl.constexpr,
    scale: tl.constexpr,
    causal: tl.constexpr,
    query_width: tl.constexpr,
    value_width: tl.constexpr,
    block: tl.constexpr,
):
    position = tl.program_id(0)
    head = tl.program_id(1)
    sequence = tl.program_id(2)
    query_start = tl.load(query_starts + sequence)
    query_end = tl.load(query_starts + sequence + 1)
    key_start = tl.load(key_starts + sequence)
    key_end = tl.load(key_starts + sequence + 1)
    if query_start + position >= query_end:
        return
    columns = tl.arange(0, query_width)
    values = tl.arange(0, value_width)
    current_query = tl.load(
        query
        + (query_start + position) * query_token_stride
        + head * query_head_stride
        + columns * query_column_stride,
        columns < query_dim,
        0,
    ).to(tl.float32)
    maximum = tl.full((), -float("inf"), tl.float32)
    denominator = tl.full((), 0, tl.float32)
    accumulator = tl.full((value_width,), 0, tl.float32)
    limit = key_end - key_start
    if causal:
        limit = tl.minimum(
            limit, position + key_end - key_start - query_end + query_start + 1
        )
    for start in range(0, limit, block):
        rows = start + tl.arange(0, block)
        current_key = tl.load(
            key
            + (key_start + rows[:, None]) * key_token_stride
            + head * key_head_stride
            + columns[None, :] * key_column_stride,
            (rows[:, None] < limit) & (columns[None, :] < query_dim),
            0,
        ).to(tl.float32)
        scores = tl.sum(current_key * current_query[None, :], 1) * scale
        scores = tl.where(rows < limit, scores, -float("inf"))
        next_maximum = tl.maximum(maximum, tl.max(scores, 0))
        correction = tl.exp(maximum - next_maximum)
        probability = tl.exp(scores - next_maximum)
        current_value = tl.load(
            value
            + (key_start + rows[:, None]) * value_token_stride
            + head * value_head_stride
            + values[None, :] * value_column_stride,
            (rows[:, None] < limit) & (values[None, :] < value_dim),
            0,
        ).to(tl.float32)
        accumulator = accumulator * correction + tl.sum(
            probability[:, None] * current_value, 0
        )
        denominator = denominator * correction + tl.sum(probability, 0)
        maximum = next_maximum
    tl.store(
        output + ((query_start + position) * heads + head) * value_dim + values,
        tl.where(denominator > 0, accumulator / denominator, 0),
        values < value_dim,
    )
    tl.store(
        lse + head * total_queries + query_start + position,
        maximum + tl.log(denominator),
    )


def attention_partial(
    query, key, value, query_starts, key_starts, max_query_len, scale, causal
):
    output = torch.empty(
        (query.shape[0], query.shape[1], value.shape[-1]),
        device=query.device,
        dtype=torch.float32,
    )
    lse = torch.empty(
        (query.shape[1], query.shape[0]),
        device=query.device,
        dtype=torch.float32,
    )
    if query.shape[0] == 0:
        return output, lse
    _attention_partial[(max_query_len, query.shape[1], query_starts.numel() - 1)](
        query,
        key,
        value,
        query_starts,
        key_starts,
        output,
        lse,
        query.stride(0),
        query.stride(1),
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        query.stride(2),
        key.stride(2),
        value.stride(2),
        query.shape[1],
        query.shape[-1],
        value.shape[-1],
        query.shape[0],
        scale,
        causal,
        triton.next_power_of_2(query.shape[-1]),
        triton.next_power_of_2(value.shape[-1]),
        16,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output, lse
