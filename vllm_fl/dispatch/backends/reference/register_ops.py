# Copyright (c) 2026 BAAI. All rights reserved.

"""
Reference backend operator registrations.

This module registers all REFERENCE (PyTorch) implementations.
"""

from __future__ import annotations

import functools

from vllm_fl.dispatch.types import BackendImplKind, BackendPriority, OpImpl


def _bind_is_available(fn, is_available_fn):
    """Wrap a function and bind _is_available attribute for OpImpl.is_available() check."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    wrapper._is_available = is_available_fn
    return wrapper


def _reference_w8a8_moe_experts(
    *, activation, global_num_experts, output=None, **kwargs
):
    """Use the independent PyTorch W8A8 path when policy requests reference."""
    if activation != "silu":
        raise NotImplementedError("Reference W8A8 MoE supports SwiGLU only")
    del global_num_experts

    from vllm_fl.quantization.w8a8.moe_experts import _native_w8a8_fused_experts

    return _native_w8a8_fused_experts(**kwargs)


def _mhc_fp32_projection(rows, weight):
    """Native FP32 projection used by the mHC epilogue on non-tiled layouts."""
    return rows.flatten(1).float() @ weight.t()


def _prepare_w8a8_linear_weight(weight):
    """Retain the ordinary contiguous [K,N] scaled-mm weight layout."""
    return weight.t().contiguous()


def register_builtins(registry) -> None:
    """
    Register all PyTorch (REFERENCE) operator implementations.

    Args:
        registry: Registry to register into
    """
    from .reference import ReferenceBackend

    backend = ReferenceBackend()
    is_avail = backend.is_available

    # ReferenceBackend implements only part of the dispatch surface on some
    # vLLM 0.24 builds. One absent optional MoE helper must not prevent all
    # available PyTorch fallbacks from registering.
    op_names = (
        "dynamic_per_token_quant_int8",
        "silu_and_mul",
        "gelu_and_mul",
        "rms_norm",
        "rotary_embedding",
        "attention_backend",
        "moe_align_block_size",
        "moe_sum",
        "topk_softmax",
        "invoke_fused_moe_triton_kernel",
        "grouped_topk",
    )
    impls = []
    for op_name in op_names:
        fn = getattr(backend, op_name, None)
        if fn is None:
            continue
        impls.append(
            OpImpl(
                op_name=op_name,
                impl_id="reference.torch",
                kind=BackendImplKind.REFERENCE,
                fn=_bind_is_available(fn, is_avail),
                vendor=None,
                priority=BackendPriority.REFERENCE,
            )
        )

    impls.append(
        OpImpl(
            op_name="w8a8_moe_experts",
            impl_id="reference.torch",
            kind=BackendImplKind.REFERENCE,
            fn=_bind_is_available(_reference_w8a8_moe_experts, is_avail),
            vendor=None,
            priority=BackendPriority.REFERENCE,
        )
    )

    impls.append(
        OpImpl(
            op_name="prepare_w8a8_linear_weight",
            impl_id="reference.torch",
            kind=BackendImplKind.REFERENCE,
            fn=_bind_is_available(_prepare_w8a8_linear_weight, is_avail),
            vendor=None,
            priority=BackendPriority.REFERENCE,
        )
    )
    impls.append(
        OpImpl(
            op_name="mhc_fp32_projection",
            impl_id="reference.torch",
            kind=BackendImplKind.REFERENCE,
            fn=_bind_is_available(_mhc_fp32_projection, is_avail),
            vendor=None,
            priority=BackendPriority.REFERENCE,
        )
    )
    registry.register_many(impls)
