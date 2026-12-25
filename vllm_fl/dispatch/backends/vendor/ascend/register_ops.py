# Copyright (c) 2026 BAAI. All rights reserved.

"""
Ascend backend operator registrations.

This module registers all VENDOR (Ascend) implementations.
"""

from __future__ import annotations

import functools

import torch

from vllm_fl.dispatch.registry import OpRegistry
from vllm_fl.dispatch.types import BackendImplKind, BackendPriority, OpImpl


def _bind_is_available(fn, is_available_fn):
    """Wrap a function and bind _is_available attribute for OpImpl.is_available() check."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    wrapper._is_available = is_available_fn
    return wrapper


def _grouped_moe_experts(*args, **kwargs):
    # Import the NPU implementation only after the Ascend provider is chosen.
    from .impl.grouped_moe import grouped_experts

    return grouped_experts(*args, **kwargs)


def _has_dynamic_linear() -> bool:
    import torch_npu

    return all(
        callable(getattr(torch_npu, name, None))
        for name in ("npu_dynamic_quant", "npu_quant_matmul")
    )


def _w8a8_dynamic_linear(x, weight, weight_scale, bias=None):
    """Dynamic token INT8 by channel INT8, with pre-transposed [K, N] weights."""
    import torch_npu

    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("Ascend dynamic W8A8 requires FP16 or BF16 input")
    if bias is not None and bias.dtype != x.dtype:
        raise TypeError("Ascend dynamic W8A8 bias must match the input dtype")
    quantized, scales = torch_npu.npu_dynamic_quant(x)
    return torch_npu.npu_quant_matmul(
        quantized,
        weight,
        weight_scale,
        pertoken_scale=scales,
        bias=bias,
        output_dtype=x.dtype,
    )


def _w8a8_moe_experts(*, w1_bias, w2_bias, **kwargs):
    """Choose the native NPU kernel by the checkpoint's bias contract."""
    from vllm_fl.quantization.w8a8.moe_experts import (
        _ascend_w8a8_grouped_experts,
        _native_w8a8_fused_experts,
    )

    if kwargs.pop("activation") != "silu":
        raise NotImplementedError("Ascend W8A8 MoE supports SwiGLU only")
    kwargs.pop("global_num_experts")
    grouped_biases_supported = kwargs["hidden_states"].dtype in {
        torch.bfloat16,
        torch.float16,
    } and all(bias is None or bias.dtype == torch.int32 for bias in (w1_bias, w2_bias))
    implementation = (
        _ascend_w8a8_grouped_experts
        if grouped_biases_supported
        else _native_w8a8_fused_experts
    )
    return implementation(w1_bias=w1_bias, w2_bias=w2_bias, **kwargs)


def register_builtins(registry: OpRegistry) -> None:
    """
    Register all Ascend (VENDOR) operator implementations.

    Args:
        registry: Registry to register into
    """
    from .ascend import AscendBackend

    backend = AscendBackend()
    is_avail = backend.is_available

    impls = [
        OpImpl(
            op_name="topk_softmax",
            impl_id="vendor.ascend",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.topk_softmax, is_avail),
            vendor="ascend",
            priority=BackendPriority.VENDOR,
        ),
        # Activation
        OpImpl(
            op_name="silu_and_mul",
            impl_id="vendor.ascend",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.silu_and_mul, is_avail),
            vendor="ascend",
            priority=BackendPriority.VENDOR,
        ),
        # Normalization
        OpImpl(
            op_name="rms_norm",
            impl_id="vendor.ascend",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.rms_norm, is_avail),
            vendor="ascend",
            priority=BackendPriority.VENDOR,
        ),
        # Rotary Embedding
        OpImpl(
            op_name="rotary_embedding",
            impl_id="vendor.ascend",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.rotary_embedding, is_avail),
            vendor="ascend",
            priority=BackendPriority.VENDOR,
        ),
        # Attention Backend
        OpImpl(
            op_name="attention_backend",
            impl_id="vendor.ascend",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.attention_backend, is_avail),
            vendor="ascend",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="grouped_moe_experts",
            impl_id="vendor.ascend",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(_grouped_moe_experts, is_avail),
            vendor="ascend",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="w8a8_dynamic_per_token_linear",
            impl_id="vendor.ascend",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                _w8a8_dynamic_linear, lambda: is_avail() and _has_dynamic_linear()
            ),
            vendor="ascend",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="w8a8_moe_experts",
            impl_id="vendor.ascend",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(_w8a8_moe_experts, is_avail),
            vendor="ascend",
            priority=BackendPriority.VENDOR,
        ),
    ]

    from .impl import deepseek_v4

    for name, fn in (
        ("deepseek_v4_pack_index_key", deepseek_v4.pack_index_key),
        ("deepseek_v4_index_topk", deepseek_v4.index_topk),
    ):
        impls.append(
            OpImpl(
                op_name=name,
                impl_id="vendor.ascend",
                kind=BackendImplKind.VENDOR,
                fn=_bind_is_available(
                    fn, lambda: is_avail() and deepseek_v4.available()
                ),
                vendor="ascend",
                priority=BackendPriority.VENDOR,
            )
        )

    for op_name in ("gdn_decode", "gdn_prefill"):
        impls.append(
            OpImpl(
                op_name=op_name,
                impl_id="vendor.ascend",
                kind=BackendImplKind.VENDOR,
                fn=_bind_is_available(getattr(backend, op_name), is_avail),
                vendor="ascend",
                priority=BackendPriority.VENDOR,
            )
        )
    impls.append(
        OpImpl(
            op_name="fused_experts",
            impl_id="vendor.ascend",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.fused_experts, is_avail),
            vendor="ascend",
            priority=BackendPriority.VENDOR,
        )
    )
    registry.register_many(impls)
