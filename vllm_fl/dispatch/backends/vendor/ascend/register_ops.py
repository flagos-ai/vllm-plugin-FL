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


def _minimax_qk(*args, **kwargs):
    from .impl.minimax_m3_qk import fused_minimax_m3_qknorm_rope_kv_insert

    return fused_minimax_m3_qknorm_rope_kv_insert(*args, **kwargs)


def _minimax_attention(name, *args, **kwargs):
    from .impl.minimax_m3_attention import get_flag_attention_op

    return get_flag_attention_op(name)(*args, **kwargs)


def _topk_sigmoid(*args, **kwargs):
    from .impl.fused_moe import topk_sigmoid

    return topk_sigmoid(*args, **kwargs)


def _has_topk_sigmoid():
    import torch_npu

    return callable(getattr(torch_npu, "npu_moe_gating_top_k", None))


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
        OpImpl(
            op_name="topk_sigmoid",
            impl_id="vendor.ascend",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                _topk_sigmoid, lambda: is_avail() and _has_topk_sigmoid()
            ),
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
            op_name="w8a8_moe_experts",
            impl_id="vendor.ascend",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(_w8a8_moe_experts, is_avail),
            vendor="ascend",
            priority=BackendPriority.VENDOR,
        ),
    ]

    from .impl.minimax_m3_attention import (
        ATTENTION_CALLS,
        get_flag_attention_op,
        has_qk_primitives,
    )

    impls.append(
        OpImpl(
            op_name="minimax_m3_qknorm_rope_kv_insert",
            impl_id="vendor.ascend",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                _minimax_qk, lambda: is_avail() and has_qk_primitives()
            ),
            vendor="ascend",
            priority=BackendPriority.VENDOR,
        )
    )
    for name in ATTENTION_CALLS:
        impls.append(
            OpImpl(
                op_name=name,
                impl_id="vendor.ascend",
                kind=BackendImplKind.VENDOR,
                fn=_bind_is_available(
                    functools.partial(_minimax_attention, name),
                    lambda name=name: is_avail()
                    and callable(get_flag_attention_op(name)),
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
