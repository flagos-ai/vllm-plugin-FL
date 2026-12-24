# Copyright (c) 2026 FlagOS Contributors. All rights reserved.

"""FlagGems provider for dynamic per-token INT8 MoE experts."""

import inspect
from functools import cache

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


def _flaggems_fused_experts_impl(**kwargs):
    """Resolve FlagGems lazily after the platform runtime is initialized."""
    from flaggems_vllm import fused_experts_impl

    return fused_experts_impl(**kwargs)


@cache
def _clamped_experts():
    from flaggems_vllm.ops.fused_moe import fused_experts_impl

    required = {"gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit"}
    if not required.issubset(inspect.signature(fused_experts_impl).parameters):
        raise NotImplementedError("Installed FlagGems-vllm lacks clamped W8A8 experts")
    return fused_experts_impl


@cache
def _supports_output(experts):
    return "output" in inspect.signature(experts).parameters


def w8a8_moe_experts(
    *,
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    w1_scale,
    w2_scale,
    w1_bias,
    w2_bias,
    expert_map,
    apply_router_weight_on_input,
    activation,
    global_num_experts,
    clamp_limit,
    output=None,
):
    if activation != "silu":
        raise NotImplementedError("FlagGems W8A8 MoE supports SwiGLU only")

    experts = _flaggems_fused_experts_impl
    activation_params = {}
    if clamp_limit is not None and clamp_limit > 0:
        # Split gate/up layout, SiLU multiplier 1, no additive up bias.
        # This FGV entry applies the clamp before the second INT8 quantizer.
        experts = _clamped_experts()
        activation = "swigluoai_uninterleave"
        activation_params = dict(
            gemm1_alpha=1.0, gemm1_beta=0.0, gemm1_clamp_limit=clamp_limit
        )
    if (
        output is not None
        and output.is_contiguous()
        and not torch._C._overlaps(output, hidden_states)
    ):
        provider = experts
        if provider is _flaggems_fused_experts_impl:
            from flaggems_vllm import fused_experts_impl

            provider = fused_experts_impl
        if _supports_output(provider):
            activation_params["output"] = output
            logger.info_once(
                "FGV W8A8 experts write directly to the caller output buffer."
            )
    return experts(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        inplace=False,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        use_fp8_w8a8=False,
        use_int8_w8a8=True,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=True,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        a1_scale=None,
        a2_scale=None,
        block_shape=None,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        **activation_params,
    )
