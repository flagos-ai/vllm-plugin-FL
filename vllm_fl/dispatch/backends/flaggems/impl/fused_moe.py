# Copyright (c) 2026 BAAI. All rights reserved.

"""
FlagGems fused moe operator implementations.
"""

import os

import torch

from vllm.triton_utils import triton
from vllm.utils.math_utils import round_up

import vllm_fl.envs as fl_envs

# MetaX small-route alignment via the public FlagGems-vllm API.
# Rollback: VLLM_FL_MOE_ALIGN_SMALL_FUSED=0 and restart the service.
_MOE_ALIGN_SMALL_FUSED = os.environ.get(
    "VLLM_FL_MOE_ALIGN_SMALL_FUSED", "1"
).lower() not in ("0", "false", "no")


def _is_metax_platform() -> bool:
    try:
        from vllm.platforms import current_platform
    except Exception:
        return False
    return getattr(current_platform, "vendor_name", None) == "metax"


def _use_metax_small_fused(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    pad_sorted_ids: bool,
) -> bool:
    return (
        _MOE_ALIGN_SMALL_FUSED
        and not pad_sorted_ids
        and block_size == 16
        and 0 < num_experts <= 64
        and topk_ids.dtype == torch.int32
        and 0 < topk_ids.numel() <= 32
        and _is_metax_platform()
    )


def moe_align_block_size_flaggems(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: torch.Tensor | None = None,
    pad_sorted_ids: bool = False,
    ignore_invalid_experts: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_metax_small_fused(topk_ids, block_size, num_experts, pad_sorted_ids):
        try:
            from flaggems_vllm.extensions import moe_align_block_size_small_fused
        except ImportError:
            pass
        else:
            sorted_ids, expert_ids, num_tokens_post_pad = (
                moe_align_block_size_small_fused(
                    topk_ids,
                    num_experts,
                    block_size,
                )
            )
            if expert_map is not None:
                expert_ids = expert_map[expert_ids]
            return sorted_ids, expert_ids, num_tokens_post_pad

    if fl_envs.VLLM_FL_USE_FLAGGEMS_VLLM:
        from flaggems_vllm import moe_align_block_size_triton
    else:
        from flag_gems import moe_align_block_size_triton

    max_num_tokens_padded = topk_ids.numel() + num_experts * (block_size - 1)
    if pad_sorted_ids:
        max_num_tokens_padded = round_up(max_num_tokens_padded, block_size)
    if topk_ids.numel() < num_experts:
        max_num_tokens_padded = min(
            topk_ids.numel() * block_size, max_num_tokens_padded
        )
    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )
    max_num_m_blocks = triton.cdiv(max_num_tokens_padded, block_size)
    expert_ids = torch.empty(
        (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
    )
    num_tokens_post_pad = torch.empty((1), dtype=torch.int32, device=topk_ids.device)
    # TODO(lms): ignore_invalid_experts not effective now
    # moe_align_block_size has optimize version to filtered out
    # all invalid experts directly when counting the number of experts
    moe_align_block_size_triton(
        topk_ids,
        num_experts,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
    )
    if expert_map is not None:
        expert_ids = expert_map[expert_ids]

    return sorted_ids, expert_ids, num_tokens_post_pad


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
    if fl_envs.VLLM_FL_USE_FLAGGEMS_VLLM:
        from flaggems_vllm import invoke_fused_moe_triton_kernel
    else:
        from flag_gems import invoke_fused_moe_triton_kernel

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
    if fl_envs.VLLM_FL_USE_FLAGGEMS_VLLM:
        from flaggems_vllm import moe_sum
    else:
        from flag_gems import moe_sum

    moe_sum(inp, out)
