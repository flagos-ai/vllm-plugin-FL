# Copyright (c) 2025 BAAI. All rights reserved.
# Adapted from https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/model_executor/layers/fused_moe/layer.py
# Below is the original copyright:
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Optional

import torch
import torch.nn.functional as F
import torch_npu


def topk_softmax(topk_weights, topk_ids, token_expert_indices, gating_output, renormalize):
    """Tensor reference for FL's softmax router; its scratch output is unused."""
    scores = gating_output.float().softmax(dim=-1)
    weights, indices = scores.topk(topk_weights.shape[-1], dim=-1)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    topk_weights.copy_(weights)
    topk_ids.copy_(indices.to(topk_ids.dtype))
    return topk_weights, topk_ids


def _torch_fused_experts_impl(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    inplace: bool = False,
    activation: str = "silu",
    apply_router_weight_on_input: bool = False,
    global_num_experts: int = -1,
    expert_map: torch.Tensor | None = None,
    w1_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Unquantized local-expert routing and GMM using packaged torch_npu ops.

    Mirrors current vLLM-Ascend AllGather dispatch/MLP/combine semantics.
    Routing produces fixed-size expanded tensors; no host reads or dynamic
    boolean-indexed expert batches occur during graph capture.
    """
    if hasattr(activation, "value"):
        activation = activation.value

    num_tokens = hidden_states.size(0)
    num_experts = w1.size(0)
    first_expert = 0
    if expert_map is not None:
        from vllm.distributed import get_ep_group

        group = get_ep_group()
        total_experts = expert_map.numel()
        if (global_num_experts not in (-1, total_experts)
                or total_experts != num_experts * group.world_size):
            raise NotImplementedError("Ascend EP requires evenly partitioned experts")
        first_expert = group.rank_in_group * num_experts
        global_num_experts = total_experts
        # Keep global IDs for routing; each rank contributes only its experts.
        local_mask = expert_map[topk_ids.long()] != -1
        topk_weights = topk_weights * local_mask
    elif global_num_experts not in (-1, num_experts):
        raise NotImplementedError("Sharded Ascend experts require an expert map")
    else:
        global_num_experts = num_experts

    if apply_router_weight_on_input and topk_ids.size(1) != 1:
        raise NotImplementedError(
            "Ascend grouped MoE only supports apply_router_weight_on_input when top_k == 1"
        )
    if activation not in (
        "silu",
        "gelu",
        "gelu_tanh",
        "relu2",
        "silu_no_mul",
        "gelu_no_mul",
        "relu2_no_mul",
    ):
        raise NotImplementedError(f"Unsupported Ascend MoE activation: {activation}")
    if num_tokens == 0:
        return hidden_states if inplace else torch.empty_like(hidden_states)

    if apply_router_weight_on_input:
        routed_input = hidden_states * topk_weights.to(hidden_states.dtype)
        unpermute_probs = (
            local_mask.to(topk_weights.dtype) if expert_map is not None else None
        )
    else:
        routed_input = hidden_states
        unpermute_probs = topk_weights

    # The current rc1 dispatcher uses count-mode expert tokens and pairs its
    # init-routing interface with token_unpermute (not finalize_routing).
    # Use global IDs with a contiguous local range, including nonzero offsets.
    routed, row_indices, expert_tokens, _ = torch_npu.npu_moe_init_routing_v2(
        routed_input,
        topk_ids.to(torch.int32),
        active_num=num_tokens * topk_ids.size(1),
        expert_num=global_num_experts,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        active_expert_range=[first_expert, first_expert + num_experts],
        quant_mode=-1,
    )
    group_list = expert_tokens.to(torch.int64)
    # vLLM retains [E, N, K] weights. GMM expects [E, K, N]; match
    # current rc1 moe_mlp.py's need_trans path without rewriting parameters.
    gmm1_kwargs = dict(
        x=[routed],
        weight=[w1.transpose(1, 2)],
        split_item=2,
        group_list_type=1,
        group_type=0,
        group_list=group_list,
    )
    if w1_bias is not None:
        gmm1_kwargs["bias"] = [w1_bias]
    gate_up = torch_npu.npu_grouped_matmul(**gmm1_kwargs)[0]

    if activation == "silu":
        activated = torch_npu.npu_swiglu(gate_up)
    elif activation in ("gelu", "gelu_tanh"):
        gate, up = gate_up.chunk(2, dim=-1)
        activated = F.gelu(
            gate, approximate="tanh" if activation == "gelu_tanh" else "none"
        ) * up
    elif activation == "relu2":
        gate, up = gate_up.chunk(2, dim=-1)
        activated = F.relu(gate).square() * up
    elif activation == "silu_no_mul":
        activated = F.silu(gate_up)
    elif activation == "relu2_no_mul":
        activated = F.relu(gate_up).square()
    else:
        activated = F.gelu(gate_up)

    gmm2_kwargs = dict(
        x=[activated],
        weight=[w2.transpose(1, 2)],
        split_item=2,
        group_list_type=1,
        group_type=0,
        group_list=group_list,
    )
    if w2_bias is not None:
        gmm2_kwargs["bias"] = [w2_bias]
    expert_output = torch_npu.npu_grouped_matmul(**gmm2_kwargs)[0]

    if expert_map is not None:
        # Only the compact local-route prefix is defined by GMM. Unpermute
        # must not expose stale/NaN tail storage even with a zero probability.
        valid_rows = torch.arange(
            expert_output.size(0), device=expert_output.device
        ) < group_list.sum()
        expert_output = torch.where(valid_rows[:, None], expert_output, 0)
        # Native v2 marks remote routes as -1. abs(-1) would read row 1,
        # which is out of bounds when N * topk == 1; use a safe masked row.
        sorted_indices = row_indices.clamp_min(0)
    else:
        sorted_indices = torch.abs(row_indices)
    result = torch_npu.npu_moe_token_unpermute(
        permuted_tokens=expert_output,
        sorted_indices=sorted_indices,
        probs=unpermute_probs,
    )
    if inplace:
        hidden_states.copy_(result)
        return hidden_states
    return result


def fused_experts_impl(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    inplace: bool = False,
    activation: str = "silu",
    apply_router_weight_on_input: bool = False,
    use_fp8_w8a8: bool = False,
    use_int8_w8a8: bool = False,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    per_channel_quant: bool = False,
    global_num_experts: int = -1,
    expert_map: Optional[torch.Tensor] = None,
    w1_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    w1_zp: Optional[torch.Tensor] = None,
    w2_zp: Optional[torch.Tensor] = None,
    a1_scale: Optional[torch.Tensor] = None,
    a2_scale: Optional[torch.Tensor] = None,
    block_shape: Optional[list[int]] = None,
    w1_bias: Optional[torch.Tensor] = None,
    w2_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if any((use_fp8_w8a8, use_int8_w8a8, use_int8_w8a16, use_int4_w4a16,
            per_channel_quant)) or any(value is not None for value in (
                w1_scale, w2_scale, w1_zp, w2_zp, a1_scale, a2_scale,
                block_shape)):
        raise NotImplementedError("Ascend grouped MoE supports unquantized weights only")
    # Check constraints.
    if use_int4_w4a16:
        assert hidden_states.size(1) // 2 == w1.size(2), "Hidden size mismatch"
    else:
        assert hidden_states.size(1) == w1.size(2), (
            f"Hidden size mismatch {hidden_states.size(1)} != {w1.size(2)}"
        )

    assert topk_weights.size() == topk_ids.size(), "topk shape mismatch"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.stride(-1) == 1, "Stride of last dimension must be 1"
    assert w2.stride(-1) == 1, "Stride of last dimension must be 1"
    assert hidden_states.dtype in [torch.float16, torch.bfloat16]

    # All expert routing, computation and reduction stay on the device.
    return _torch_fused_experts_impl(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        inplace=inplace,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
    )
