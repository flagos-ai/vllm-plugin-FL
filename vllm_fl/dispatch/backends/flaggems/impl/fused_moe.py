# Copyright (c) 2026 BAAI. All rights reserved.

"""
FlagGems fused moe operator implementations.
"""

import torch

from vllm.triton_utils import triton
from vllm.utils.math_utils import round_up

import vllm_fl.envs as fl_envs
from vllm_fl.dispatch.capabilities import get_flaggems_operator


def moe_align_block_size_flaggems(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: torch.Tensor | None = None,
    pad_sorted_ids: bool = False,
    ignore_invalid_experts: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group invalid routes under one trailing expert and exclude its blocks."""
    moe_align_block_size = get_flaggems_operator("moe_align_block_size")

    count = topk_ids.numel()
    if count == 0:
        empty = topk_ids.new_empty(0, dtype=torch.int32)
        return empty, empty, empty.new_zeros(1)

    valid = (topk_ids >= 0) & (topk_ids < num_experts)
    if ignore_invalid_experts and expert_map is not None:
        valid &= expert_map[topk_ids.clamp(0, num_experts - 1).long()] >= 0
    routed = torch.where(valid, topk_ids, num_experts).contiguous()
    sorted_ids, experts, padded = moe_align_block_size(
        routed, block_size, num_experts + 1, pad_sorted_ids=pad_sorted_ids
    )
    discarded = (~valid).sum(dtype=torch.int32)
    padded = padded - round_up(discarded, block_size)

    max_num_tokens_padded = count + num_experts * (block_size - 1)
    if pad_sorted_ids:
        max_num_tokens_padded = round_up(max_num_tokens_padded, block_size)
    if count < num_experts:
        max_num_tokens_padded = min(count * block_size, max_num_tokens_padded)
    sorted_ids = sorted_ids[:max_num_tokens_padded]
    positions = torch.arange(max_num_tokens_padded, device=topk_ids.device)
    sorted_ids = torch.where(positions < padded, sorted_ids, count)
    experts = experts[: triton.cdiv(max_num_tokens_padded, block_size)]
    active = (experts >= 0) & (experts < num_experts)
    if expert_map is not None:
        experts = expert_map[experts.clamp(0, num_experts - 1).long()]
    return sorted_ids, torch.where(active, experts, -1), padded


def topk_softmax_flaggems(
    topk_weights, topk_indices, token_expert_indices, gating_output, renormalize=False
):
    if fl_envs.VLLM_FL_USE_FLAGGEMS_VLLM:
        from flaggems_vllm import topk_softmax

        topk_softmax(
            topk_weights, topk_indices, token_expert_indices, gating_output, renormalize
        )
        return topk_weights, topk_indices

    from flag_gems import topk_softmax

    try:
        topk_softmax(
            topk_weights,
            topk_indices,
            token_expert_indices,
            gating_output,
            renormalize,
        )
    except:
        topk_softmax(topk_weights, topk_indices, token_expert_indices, gating_output)
        if renormalize:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_weights, topk_indices


def invoke_fused_moe_triton_kernel_flaggems(
    A,
    B,
    C,
    A_scale,
    B_scale,
    topk_weights,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_padded,
    mul_routed_weight,
    top_k,
    config,
    compute_type,
    use_fp8_w8a8,
    use_int8_w8a8,
    use_int8_w8a16,
    use_int4_w4a16,
    per_channel_quant,
    block_shape=None,
    B_bias=None,
):
    invoke_fused_moe_triton_kernel = get_flaggems_operator(
        "invoke_fused_moe_triton_kernel"
    )

    invoke_fused_moe_triton_kernel(
        A,
        B,
        C,
        A_scale,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        top_k,
        config,
        compute_type,
        use_fp8_w8a8,
        use_int8_w8a8,
        use_int8_w8a16,
        use_int4_w4a16,
        per_channel_quant,
        block_shape=block_shape,
        B_bias=B_bias,
    )


def grouped_topk_flaggems(
    scores,
    n_group,
    topk_group,
    topk,
    renormalize,
    routed_scaling_factor,
    bias,
    scoring_func=0,
):
    if fl_envs.VLLM_FL_USE_FLAGGEMS_VLLM:
        from flaggems_vllm import grouped_topk
    else:
        from flag_gems import grouped_topk

    return grouped_topk(
        scores,
        n_group,
        topk_group,
        topk,
        renormalize,
        routed_scaling_factor,
        bias,
        scoring_func,
    )


def moe_sum_flaggems(inp, out):
    if out.numel() == 0:
        return
    if fl_envs.VLLM_FL_USE_FLAGGEMS_VLLM:
        from flaggems_vllm import moe_sum

        # FlagGems-vLLM handles arbitrary hidden strides in both loads and stores.
        return moe_sum(inp, out)

    from flag_gems import moe_sum

    if inp.stride(-1) == 1 and out.stride(-1) == 1:
        return moe_sum(inp, out)
    target = out if out.is_contiguous() else out.new_empty(out.shape)
    moe_sum(inp.contiguous(), target)
    if target is not out:
        out.copy_(target)
