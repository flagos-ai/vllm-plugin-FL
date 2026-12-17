"""Register Hygon vendor implementations with the dispatch registry."""

from __future__ import annotations

import functools
import os

from vllm_fl.dispatch.capabilities import get_vendor_operator
from vllm_fl.dispatch.registry import OpRegistry
from vllm_fl.dispatch.types import BackendImplKind, BackendPriority, OpImpl


def _bind_is_available(fn, is_available_fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    wrapper._is_available = is_available_fn
    return wrapper


def register_builtins(registry: OpRegistry) -> None:
    """Register Hygon operators and defer library checks to dispatch."""
    from .hygon import HygonBackend
    from .patch import apply_hygon_patches

    backend = HygonBackend()
    is_avail = backend.is_available
    if is_avail():
        apply_hygon_patches()

    def rotary_available():
        return is_avail() and callable(
            get_vendor_operator("lightop.op", "rotary_embedding_fuse")
        )

    def aiter_available(*symbols, module="aiter"):
        def available():
            return (
                is_avail()
                and os.environ.get("VLLM_ROCM_USE_AITER", "0") == "1"
                and all(callable(get_vendor_operator(module, name)) for name in symbols)
            )

        return available

    impls = [
        # Quantization
        OpImpl(
            op_name="fused_moe_wna16",
            impl_id="vendor.hygon",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                backend.fused_moe_wna16,
                aiter_available("fused_moe", module="aiter.ops.triton.moe_op"),
            ),
            vendor="hygon",
            priority=BackendPriority.VENDOR,
        ),
        # Activation
        OpImpl(
            op_name="silu_and_mul",
            impl_id="vendor.hygon",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                backend.silu_and_mul, aiter_available("silu_and_mul")
            ),
            vendor="hygon",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="gelu_and_mul",
            impl_id="vendor.hygon",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                backend.gelu_and_mul,
                aiter_available("gelu_and_mul", "gelu_tanh_and_mul"),
            ),
            vendor="hygon",
            priority=BackendPriority.VENDOR,
        ),
        # Normalization
        OpImpl(
            op_name="rms_norm",
            impl_id="vendor.hygon",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                backend.rms_norm,
                aiter_available("rms_norm_cu", "fused_add_rms_norm_cu"),
            ),
            vendor="hygon",
            priority=BackendPriority.VENDOR,
        ),
        # Rotary Embedding
        OpImpl(
            op_name="rotary_embedding",
            impl_id="vendor.hygon",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.rotary_embedding, rotary_available),
            vendor="hygon",
            priority=BackendPriority.VENDOR,
        ),
        # Attention Backend
        OpImpl(
            op_name="attention_backend",
            impl_id="vendor.hygon",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.attention_backend, is_avail),
            vendor="hygon",
            priority=BackendPriority.VENDOR,
        ),
        # MoE
        OpImpl(
            op_name="moe_align_block_size",
            impl_id="vendor.hygon",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                backend.moe_align_block_size, aiter_available("moe_align_block_size")
            ),
            vendor="hygon",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="moe_sum",
            impl_id="vendor.hygon",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                backend.moe_sum,
                aiter_available("triton_moe_sum", module="aiter.ops.triton.fused_moe"),
            ),
            vendor="hygon",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="topk_softmax",
            impl_id="vendor.hygon",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                backend.topk_softmax, aiter_available("topk_softmax")
            ),
            vendor="hygon",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="grouped_topk",
            impl_id="vendor.hygon",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                backend.grouped_topk, aiter_available("biased_grouped_topk_hip")
            ),
            vendor="hygon",
            priority=BackendPriority.VENDOR,
        ),
    ]

    sparse_fwd = get_vendor_operator("flash_mla", "flash_mla_sparse_fwd") if is_avail() else None
    if callable(sparse_fwd):
        sparse_fwd = _bind_is_available(sparse_fwd, is_avail)
        impls.append(OpImpl(
            op_name="flash_mla_sparse_fwd",
            impl_id="vendor.hygon",
            kind=BackendImplKind.VENDOR,
            fn=sparse_fwd,
            vendor="hygon",
            priority=BackendPriority.VENDOR,
        ))
    registry.register_many(impls)
