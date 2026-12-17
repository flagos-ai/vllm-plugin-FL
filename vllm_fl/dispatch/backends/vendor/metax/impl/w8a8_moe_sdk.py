# Copyright 2026 FlagOS Contributors
"""Thin deployment selection for FGV's MetaX SDK MoE GEMM providers."""

import inspect
from functools import cache

import torch

from vllm.logger import init_logger

from vllm_fl.dispatch.config import get_effective_config

logger = init_logger(__name__)


@cache
def _choices():
    choice = get_effective_config().get("moe_sdk", {})
    result = (choice.get("gemm1"), choice.get("gemm2"))
    if result != ("triton", "mctlass"):
        raise ValueError("Expected Triton G1 and MCTlass G2 for this MetaX profile")
    limit, minimum = choice.get("max_tokens"), choice.get("min_tokens")
    if (
        type(minimum) is not int
        or type(limit) is not int
        or not 16 <= minimum <= limit <= 128
    ):
        raise ValueError("MCTlass G2 is qualified only for 16 to 128 rows")
    return result, limit, minimum


def available(hardware_available):
    if not get_effective_config().get("moe_sdk"):
        return False
    if not hardware_available() or "C550" not in torch.cuda.get_device_name():
        return False
    try:
        import flaggems_vllm
        from flaggems_vllm.ops.fused_moe import fused_experts_impl
    except ImportError:
        return False
    required = {
        "gemm_backend",
        "output",
        "gemm1_clamp_limit",
        "gemm1_alpha",
        "gemm1_beta",
    }
    return required.issubset(
        inspect.signature(fused_experts_impl).parameters
    ) and callable(getattr(flaggems_vllm, "invoke_fused_moe_gemm", None))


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
    from flaggems_vllm.ops.fused_moe import fused_experts_impl

    if activation != "silu":
        raise NotImplementedError("SDK MoE requires SwiGLU")
    if hidden_states.dtype != torch.bfloat16:
        raise NotImplementedError("SDK MoE currently requires BF16 visible tensors")
    configured, limit, minimum = _choices()
    backends = (
        configured
        if minimum <= hidden_states.shape[0] <= limit
        else ("triton", "triton")
    )
    if expert_map is not None and any(b != "triton" for b in backends):
        raise NotImplementedError("SDK MoE requires EP-free routing")
    params = {}
    if clamp_limit is not None and clamp_limit > 0:
        activation = "swigluoai_uninterleave"
        params = dict(gemm1_alpha=1.0, gemm1_beta=0.0, gemm1_clamp_limit=clamp_limit)
    if (
        output is not None
        and output.is_contiguous()
        and not torch._C._overlaps(output, hidden_states)
    ):
        params["output"] = output
    logger.info_once(
        "MetaX W8A8 MoE SDK selection: G1=%s G2=%s max_tokens=%d min_tokens=%d",
        *configured,
        limit,
        minimum,
    )
    return fused_experts_impl(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        inplace=False,
        activation=activation,
        apply_router_weight_on_input=apply_router_weight_on_input,
        use_int8_w8a8=True,
        per_channel_quant=True,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_bias=w1_bias,
        w2_bias=w2_bias,
        gemm_backend=backends,
        **params,
    )
