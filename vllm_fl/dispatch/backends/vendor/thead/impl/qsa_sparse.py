# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Count-aware PPU QSA attention over the model's packed indices."""

import torch
import triton
import triton.language as tl


@triton.jit
def _ppu_qsa_sparse_attention_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    gate_ptr,
    output_ptr,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_k_dim,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_v_dim,
    stride_indices_row,
    stride_indices_column,
    stride_table_req,
    stride_table_page,
    stride_token_to_req,
    stride_gate_row,
    stride_gate_head,
    stride_gate_dim,
    stride_output_row,
    stride_output_head,
    stride_output_dim,
    num_rows,
    num_cache_blocks,
    num_requests,
    softmax_scale,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    APPLY_GATE: tl.constexpr,
    PACKED_COUNT: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    request = tl.load(token_to_req_ptr + row * stride_token_to_req)
    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, BLOCK_D)
    first_head = kv_head * GROUP_SIZE
    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :] * stride_q_dim,
        mask=(head_offsets[:, None] < GROUP_SIZE) & (dim_offsets[None, :] < HEAD_DIM),
        other=0.0,
    )
    query = (query * softmax_scale * 1.4426950408889634).to(query.dtype)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    column_offsets = tl.arange(0, BLOCK_N)

    tile_limit = TOPK
    if PACKED_COUNT:
        count = tl.load(indices_ptr + row * stride_indices_row + TOPK * stride_indices_column)
        tile_limit = tl.minimum(tl.maximum(count, 0), TOPK)
    for start in tl.range(0, tile_limit, BLOCK_N):
        columns = start + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns * stride_indices_column,
            mask=columns < TOPK,
            other=-1,
        )
        logical_page = tl.maximum(logical_token, 0) // PAGE_SIZE
        page_offset = tl.maximum(logical_token, 0) % PAGE_SIZE
        valid = (
            (row < num_rows)
            & (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + tl.minimum(tl.maximum(request, 0), num_requests - 1) * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1) * stride_table_page,
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_page[None, :] * stride_k_block
            + page_offset[None, :] * stride_k_token
            + kv_head * stride_k_head
            + dim_offsets[:, None] * stride_k_dim,
            mask=(dim_offsets[:, None] < HEAD_DIM) & valid[None, :],
            other=0.0,
        )
        values = tl.load(
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
            + dim_offsets[None, :] * stride_v_dim,
            mask=valid[:, None] & (dim_offsets[None, :] < HEAD_DIM),
            other=0.0,
        )
        scores = tl.dot(query, keys)
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    output = tl.where(
        normalizer[:, None] > 0,
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    if APPLY_GATE:
        gate = tl.load(
            gate_ptr
            + row * stride_gate_row
            + (first_head + head_offsets[:, None]) * stride_gate_head
            + dim_offsets[None, :] * stride_gate_dim,
            mask=(row < num_rows)
            & (head_offsets[:, None] < GROUP_SIZE)
            & (dim_offsets[None, :] < HEAD_DIM),
            other=0.0,
        )
        # Preserve the unfused BF16 rounding points: attention is stored as
        # BF16, sigmoid returns BF16 for a BF16 gate, then the product rounds
        # to BF16 before the original output buffer is consumed by o_proj.
        output = (
            output.to(tl.bfloat16) * tl.sigmoid(gate.to(tl.float32)).to(tl.bfloat16)
        ).to(tl.bfloat16)
    tl.store(
        output_ptr
        + row * stride_output_row
        + (first_head + head_offsets[:, None]) * stride_output_head
        + dim_offsets[None, :] * stride_output_dim,
        output,
        mask=(row < num_rows)
        & (head_offsets[:, None] < GROUP_SIZE)
        & (dim_offsets[None, :] < HEAD_DIM),
    )



def launch(q, k_cache, v_cache, logical_indices, block_table, token_to_req,
           scale, out, gate, *, packed_count=True, block_n=16, num_warps=4, num_stages=2):
    group_size = q.shape[1] // k_cache.shape[2]
    block_m = max(16, triton.next_power_of_2(group_size))
    block_d = max(16, triton.next_power_of_2(q.shape[2]))
    _ppu_qsa_sparse_attention_kernel[(q.shape[0], k_cache.shape[2])](
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        gate if gate is not None else out,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        logical_indices.stride(0),
        logical_indices.stride(1),
        block_table.stride(0),
        block_table.stride(1),
        token_to_req.stride(0),
        gate.stride(0) if gate is not None else 0,
        gate.stride(1) if gate is not None else 0,
        gate.stride(2) if gate is not None else 0,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        float(scale),
        TOPK=logical_indices.shape[1] - int(packed_count),
        PACKED_COUNT=packed_count,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        NUM_KV_HEADS=k_cache.shape[2],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        APPLY_GATE=gate is not None,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def packed_sparse_attention(
    q, k_cache, v_cache, packed, block_table, token_to_req, *,
    softmax_scale, out, gate,
):
    """Use the packed valid count and two warps for large T-Head prefill batches."""
    if (
        q.is_cuda and q.shape[0] > 64 and q.shape[1:] == (3, 256)
        and k_cache.shape[2:] == (1, 256)
        and q.dtype == k_cache.dtype == v_cache.dtype == torch.bfloat16
    ):
        return launch(
            q, k_cache, v_cache, packed, block_table, token_to_req,
            softmax_scale, out, gate, num_warps=2,
        )
    return reference_sparse_attention(
        q, k_cache, v_cache, packed, block_table, token_to_req,
        softmax_scale=softmax_scale, out=out, gate=gate,
    )


def reference_sparse_attention(
    q, k_cache, v_cache, packed, block_table, token_to_req, *,
    softmax_scale, out, gate,
):
    from flaggems_vllm import qsa_sparse_paged_attention

    return qsa_sparse_paged_attention(
        q, k_cache, v_cache, packed[:, :-1], block_table, token_to_req,
        softmax_scale=softmax_scale, out=out, gate=gate,
    )
