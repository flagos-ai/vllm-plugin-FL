# Copyright (c) 2026 BAAI. All rights reserved.
"""Explicit MetaX policy selection for BGE-M3's FP32 encoder adapter."""

import math
from functools import partial

import torch

import vllm.envs as vllm_envs
from vllm.config.vllm import get_current_vllm_config_or_none
from vllm.model_executor.parameter import BasevLLMParameter

import vllm_fl.envs as fl_envs
from vllm_fl.configs.bge_m3_metax import LINEAR_FEATURES, LINEAR_MAX_ROWS
from vllm_fl.dispatch.types import BackendImplKind, BackendPriority, OpImpl


def attention_backend(use_mla=False, use_sparse=False):
    config = get_current_vllm_config_or_none()
    model = getattr(config, "model_config", None)
    if (
        not use_mla
        and not use_sparse
        and model is not None
        and model.dtype == torch.float32
        and "BgeM3EmbeddingModelFL"
        in (getattr(model.hf_config, "architectures", None) or [])
    ):
        if not fl_envs.VLLM_FL_USE_FLAGGEMS_VLLM:
            raise RuntimeError("BGE-M3 FP32 MetaX policy requires FlagGems-vllm")
        return "vllm_fl.models.bge_m3.attention.BgeM3AttentionBackend"

    from vllm_fl.dispatch.backends.vendor.metax.metax import MacaBackend

    return MacaBackend().attention_backend(use_mla=use_mla, use_sparse=use_sparse)


def linear(native_apply, layer, x, bias=None):
    """Use public FlagGems Linear for the validated FP32 inference shapes."""
    rows = math.prod(x.shape[:-1])
    if not 0 < rows <= LINEAR_MAX_ROWS:
        return native_apply(layer, x, bias)
    weight = layer.weight
    grad_requested = torch.is_grad_enabled() and (
        x.requires_grad
        or weight.requires_grad
        or (bias is not None and bias.requires_grad)
    )
    if grad_requested:
        return native_apply(layer, x, bias)
    if isinstance(weight, BasevLLMParameter):
        # Keep loader metadata on the layer and avoid subclass dispatch on shape checks.
        weight = weight.as_subclass(torch.Tensor)
    if tuple(weight.shape) not in LINEAR_FEATURES:
        return native_apply(layer, x, bias)
    if not (
        x.device.type == "cuda"
        and x.device == weight.device
        and x.dtype == weight.dtype == torch.float32
        and x.ndim >= 2
        and weight.ndim == 2
        and x.shape[-1] == weight.shape[1]
        and x.is_contiguous()
        and weight.is_contiguous()
        and (bias is None or (bias.device == x.device and bias.dtype == x.dtype))
        and not vllm_envs.VLLM_BATCH_INVARIANT
    ):
        return native_apply(layer, x, bias)
    import flag_gems

    if flag_gems.vendor_name != "metax":
        raise RuntimeError("BGE-M3 MetaX Linear policy requires MetaX FlagGems")
    return flag_gems.linear(x, weight, bias)


def register_bge_m3_operators(registry, *, is_platform_available):
    selected_backend = partial(attention_backend)
    selected_backend._is_available = is_platform_available
    selected_linear = partial(linear)
    selected_linear._is_available = is_platform_available
    registry.register_many(
        [
            OpImpl(
                "bge_m3_linear",
                "vendor.metax.bge_m3",
                BackendImplKind.VENDOR,
                selected_linear,
                vendor="metax",
                priority=BackendPriority.VENDOR,
            ),
            OpImpl(
                "attention_backend",
                "vendor.metax.bge_m3",
                BackendImplKind.VENDOR,
                selected_backend,
                vendor="metax",
                priority=BackendPriority.VENDOR,
            ),
        ]
    )
