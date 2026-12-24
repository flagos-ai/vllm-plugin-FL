# Copyright (c) 2026 BAAI. All rights reserved.

"""Unquantized Ascend experts for vLLM's modular MoE interface."""

from collections.abc import Callable

import torch
import torch.nn.functional as F
import torch_npu


def grouped_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    activation: str,
    expert_map: torch.Tensor | None,
    apply_router_weight_on_input: bool,
    w1_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    clamp_limit: float | None = None,
    packed_activation: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Group routed rows for two native NPU matmuls, then reduce per token.

    Inputs follow FusedMoEExpertsModular.apply: the prepare stage has already
    applied input-side router weights. Missing local experts contribute zero.
    Weight tensors remain in vLLM's [expert, output, input] storage layout;
    grouped matmul accepts transposed weight views without copying the model.
    """
    if activation not in (
        "silu",
        "gelu",
        "gelu_tanh",
        "swigluoai_uninterleave",
        "silu_no_mul",
        "gelu_no_mul",
        "gelu_tanh_no_mul",
    ):
        raise NotImplementedError(f"Ascend grouped MoE activation: {activation}")
    packed_swiglu = activation == "swigluoai_uninterleave"
    if packed_swiglu != (packed_activation is not None):
        raise ValueError("Ascend grouped SwiGLU-OAI requires a configured activation")
    if clamp_limit is not None and activation not in ("silu", "swigluoai_uninterleave"):
        raise NotImplementedError(
            "Ascend grouped MoE clamp requires a SwiGLU activation"
        )

    tokens, top_k = topk_ids.shape
    if tokens == 0:
        return hidden_states.new_empty((0, w2.shape[1]))
    if (
        expert_map is None
        and not apply_router_weight_on_input
        and w1_bias is None
        and w2_bias is None
        and clamp_limit is None
        and not packed_swiglu
        and activation != "gelu_tanh_no_mul"
    ):
        # Fixed-size routing keeps all indices and expert counts on device.
        # The general path below uses nonzero-shaped tensors and cannot be
        # captured when the number of active experts changes between steps.
        from .fused_moe import _torch_fused_experts_impl

        return _torch_fused_experts_impl(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation=activation,
        )
    local_ids = topk_ids.long()
    if expert_map is not None:
        mapped = torch.index_select(
            expert_map,
            0,
            local_ids.clamp(min=0).flatten(),
        ).view_as(local_ids)
        local_ids = torch.where(
            local_ids >= 0,
            mapped,
            -1,
        )
    local_ids = local_ids.flatten()
    # Dropping nonlocal routes also handles EP ranks receiving no local work.
    routed_rows = torch.where((local_ids >= 0) & (local_ids < w1.shape[0]))[0]
    routed = hidden_states.new_zeros((tokens * top_k, w2.shape[1]))
    if routed_rows.numel() == 0:
        return routed.view(tokens, top_k, w2.shape[1]).sum(dim=1)
    expert_ids, order = torch.sort(local_ids[routed_rows])
    routed_rows = routed_rows[order]
    counts = torch.bincount(expert_ids.long(), minlength=w1.shape[0]).to(torch.int64)
    expanded = hidden_states[routed_rows // top_k].contiguous()

    def matmul(x, weight, bias):
        return torch_npu.npu_grouped_matmul(
            [x],
            [weight.transpose(1, 2)],
            bias=None if bias is None else [bias.float()],
            group_list=counts,
            group_type=0,
            group_list_type=1,
            split_item=3,
        )[0]

    gate_up = matmul(expanded, w1, w1_bias)
    if packed_activation is not None:
        # Use vLLM's packed gate/up interpretation and preserve FP32 intermediates.
        activated = packed_activation(gate_up.float()).to(gate_up.dtype)
    elif activation == "silu":
        if clamp_limit is not None:
            gate, up = gate_up.float().chunk(2, dim=-1)
            activated = (
                F.silu(gate.clamp(max=clamp_limit))
                * up.clamp(-clamp_limit, clamp_limit)
            ).to(gate_up.dtype)
        else:
            activated = torch_npu.npu_swiglu(gate_up, dim=-1)
    elif activation.endswith("_no_mul"):
        activated = (
            F.silu(gate_up)
            if activation == "silu_no_mul"
            else F.gelu(
                gate_up,
                approximate="tanh" if activation == "gelu_tanh_no_mul" else "none",
            )
        )
    else:
        gate, up = gate_up.chunk(2, dim=-1)
        activated = (
            F.gelu(
                gate,
                approximate="tanh" if activation == "gelu_tanh" else "none",
            )
            * up
        )
    expert_output = matmul(activated.contiguous(), w2, w2_bias)
    if not apply_router_weight_on_input:
        # Keep router multiplication in FP32, matching fused_moe's accumulator.
        expert_output = (
            expert_output.float() * topk_weights.flatten()[routed_rows, None]
        ).to(hidden_states.dtype)
    routed[routed_rows] = expert_output
    return routed.view(tokens, top_k, w2.shape[1]).sum(dim=1)
