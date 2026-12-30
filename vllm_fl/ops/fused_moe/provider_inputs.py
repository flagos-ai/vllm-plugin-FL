# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Adapt modular routes to the functional FlagGems-vLLM entry point."""

import torch


def prepare_fused_routes(
    weights: torch.Tensor, ids: torch.Tensor, preweighted: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    # vLLM 0.36 prepare already applied the top-1 weight to the input.
    # Applying a unit weight after GEMM2 also preserves the expert bias.
    if preweighted:
        weights = torch.ones_like(weights)
    # The pinned provider's block alignment indexes its prefix sum by expert
    # ID. Route padding to a valid expert with zero contribution. Keep the
    # router's original tensors intact for replay, EPLB and shared experts.
    invalid = ids < 0
    return weights.masked_fill(invalid, 0), ids.masked_fill(invalid, 0)


def supports_cuda_fused_routes(config) -> bool:
    """The functional provider implements unclamped, token-major SiLU."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEActivationFormat,
    )

    return (
        config.moe_backend in ("auto", "triton")
        and config.activation_format == FusedMoEActivationFormat.Standard
        and not config.is_lora_enabled
        and config.activation == MoEActivation.SILU
        and config.swiglu_limit is None
        and config.swiglu_alpha is None
        and config.swiglu_beta is None
        and config.activation_situ_beta is None
        and config.activation_situ_linear_beta is None
    )


def cuda_moe_enabled() -> bool:
    from vllm_fl.utils import (
        get_oot_blacklist,
        get_oot_whitelist,
        is_oot_enabled,
        use_flaggems_op,
    )

    whitelist = get_oot_whitelist()
    return (
        is_oot_enabled()
        and (whitelist is None or "fused_moe" in whitelist)
        and "fused_moe" not in (get_oot_blacklist() or [])
        and use_flaggems_op("fused_moe")
    )
