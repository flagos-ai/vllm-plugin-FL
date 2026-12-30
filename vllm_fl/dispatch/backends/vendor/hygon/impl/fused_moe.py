# Copyright (c) 2026 BAAI. All rights reserved.

"""MoE operators from the installed vendor library."""

import torch


def moe_align_block_size_hygon(
    topk_ids,
    block_size,
    num_experts,
    expert_map=None,
    pad_sorted_ids=False,
    ignore_invalid_experts=False,
):
    import aiter

    count = topk_ids.numel()
    if not count:
        empty = topk_ids.new_empty(0, dtype=torch.int32)
        return empty, empty, empty.new_zeros(1)
    align = aiter.moe_align_block_size
    if num_experts >= 1024:
        # The HIP kernel launches one thread per expert, including the discard bucket.
        from aiter.ops.triton.moe_align_block_size import moe_align_block_size_triton

        align = moe_align_block_size_triton

    if topk_ids.dtype not in (torch.int32, torch.int64):
        topk_ids = topk_ids.int()
    valid = (topk_ids >= 0) & (topk_ids < num_experts)
    if ignore_invalid_experts and expert_map is not None:
        valid &= expert_map[topk_ids.clamp(0, num_experts - 1).long()] >= 0
    routed = torch.where(valid, topk_ids, num_experts).contiguous()
    capacity = count + num_experts * (block_size - 1)
    if pad_sorted_ids:
        capacity = (capacity + block_size - 1) // block_size * block_size
    capacity = min(capacity, count * block_size)
    scratch_size = min(count * block_size, capacity + block_size - 1)
    sorted_ids = topk_ids.new_full((scratch_size,), count, dtype=torch.int32)
    experts = sorted_ids.new_full(((scratch_size + block_size - 1) // block_size,), -1)
    padded = sorted_ids.new_empty(1)
    align(routed, num_experts + 1, block_size, sorted_ids, experts, padded)

    discarded = (~valid).sum(dtype=torch.int32)
    padded -= (discarded + block_size - 1) // block_size * block_size
    positions = torch.arange(capacity, device=topk_ids.device)
    sorted_ids = torch.where(positions < padded, sorted_ids[:capacity], count)
    experts = experts[: (capacity + block_size - 1) // block_size]
    active = (experts >= 0) & (experts < num_experts)
    if expert_map is not None:
        experts = expert_map[experts.clamp(0, num_experts - 1).long()]
    return sorted_ids, torch.where(active, experts, -1), padded


def moe_sum_hygon(inp, out):
    from aiter.ops.triton.fused_moe import triton_moe_sum

    if out.numel() == 0:
        return
    # AITER requires both buffers to be contiguous.
    target = out if out.is_contiguous() else out.new_empty(out.shape)
    triton_moe_sum(inp.contiguous(), target)
    if target is not out:
        out.copy_(target)


def topk_softmax_hygon(
    weights, indices, token_expert_indices, logits, renormalize=False
):
    import aiter

    aiter.topk_softmax(weights, indices, token_expert_indices, logits, renormalize)
    return weights, indices


def grouped_topk_hygon(
    scores,
    n_group,
    topk_group,
    topk,
    renormalize,
    routed_scaling_factor,
    bias,
    scoring_func=0,
):
    import aiter

    # GLM passes sigmoid logits and correction bias. AITER's biased native
    # operator implements this contract; precomputed probabilities do not.
    if bias is None or scoring_func != 1:
        raise NotImplementedError(
            "AITER grouped routing requires sigmoid logits and bias"
        )
    weights = torch.empty(
        (scores.shape[0], topk), dtype=torch.float32, device=scores.device
    )
    indices = torch.empty(
        (scores.shape[0], topk), dtype=torch.int32, device=scores.device
    )
    aiter.biased_grouped_topk_hip(
        scores,
        bias,
        weights,
        indices,
        n_group,
        topk_group,
        renormalize,
        routed_scaling_factor,
    )
    return weights, indices
