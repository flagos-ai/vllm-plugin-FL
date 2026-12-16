# Copyright (c) 2026 BAAI. All rights reserved.

"""
FlagGems fused moe operator implementations.
"""

import torch

from vllm.triton_utils import triton
from vllm.utils.math_utils import round_up

import vllm_fl.envs as fl_envs
from vllm_fl.dispatch.capabilities import get_flaggems_operator


def w8a8_fused_experts_flaggems(**kwargs) -> torch.Tensor:
    """Resolve FlagGems lazily after the platform runtime is initialized."""
    if fl_envs.VLLM_FL_USE_FLAGGEMS_VLLM:
        import flaggems_vllm as fused_ops

        if fused_ops.vendor_name == "hygon":
            # The specialized gate/up kernel can skip the W8A8 scales.
            from flaggems_vllm.ops.fused_moe import fused_experts_impl

            return fused_experts_impl(**kwargs)
    else:
        import flag_gems as fused_ops

    return fused_ops.fused_experts_impl(**kwargs)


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
    all_ids, all_padded = sorted_ids, padded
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
    active = (experts >= 0) & (experts < num_experts)
    if expert_map is not None:
        experts = expert_map[experts.clamp(0, num_experts - 1).long()]
    experts = torch.where(active, experts, -1)
    # Keep the trailing -1 blocks for both FlagGems projections. Other
    # consumers still see the filtered alignment and its original capacity.
    public_experts = experts[: triton.cdiv(max_num_tokens_padded, block_size)]
    if not torch.compiler.is_compiling():
        routes = (all_ids, experts, all_padded)
        sorted_ids._fl_gemm_routes = routes
        public_experts._fl_gemm_routes = routes
        padded._fl_gemm_routes = routes
    return sorted_ids, public_experts, padded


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


def _gemm_routes(
    sorted_ids: torch.Tensor,
    experts: torch.Tensor,
    padded: torch.Tensor,
    count: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Append -1 blocks so FlagGems writes zero for each omitted output row."""
    # Reuse the unfiltered layout only for a matching alignment triple.
    if not torch.compiler.is_compiling():
        routes = getattr(sorted_ids, "_fl_gemm_routes", None)
        if (
            routes is not None
            and getattr(experts, "_fl_gemm_routes", None) is routes
            and getattr(padded, "_fl_gemm_routes", None) is routes
        ):
            return routes

    # Compiled, copied or externally aligned tensors have only the live prefix.
    device = sorted_ids.device
    slots = torch.arange(sorted_ids.numel(), device=device)
    valid = (slots < padded) & (sorted_ids >= 0) & (sorted_ids < count)
    live = torch.where(valid, sorted_ids, count)
    missing = sorted_ids.new_ones(count + 1)
    missing.scatter_(0, live.long(), 0)

    # Keep capacity static for graph replay. Compact the tail so even the
    # small-batch launch (at most one block per route) covers every row.
    ranks = missing[:-1].cumsum(0)
    capacity = sorted_ids.numel() + round_up(count, block_size)
    tokens = sorted_ids.new_full((capacity + 1,), count)
    tokens[: live.numel()] = live
    dest = torch.where(missing[:-1].bool(), padded + ranks - 1, capacity)
    tokens.scatter_(0, dest, torch.arange(count, device=device, dtype=sorted_ids.dtype))

    blocks = experts.new_full((triton.cdiv(capacity, block_size),), -1)
    starts = torch.arange(experts.numel(), device=device) * block_size
    blocks[: experts.numel()] = torch.where(starts < padded, experts, -1)
    total = padded + round_up(ranks[-1:].to(padded.dtype), block_size)
    return tokens[:-1], blocks, total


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

    if sorted_token_ids is not None and A.shape[0]:
        sorted_token_ids, expert_ids, num_tokens_post_padded = _gemm_routes(
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            A.shape[0] * top_k,
            config["BLOCK_SIZE_M"],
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
