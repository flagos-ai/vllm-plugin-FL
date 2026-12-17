# Copyright (c) 2026 BAAI. All rights reserved.

"""Evas (LPU) backend operator registrations."""

from __future__ import annotations

import functools

from vllm_fl.dispatch.types import OpImpl, BackendImplKind, BackendPriority


def _bind_is_available(fn, is_available_fn):
    """Wrap a function and bind _is_available attribute for OpImpl.is_available() check."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    wrapper._is_available = is_available_fn
    return wrapper


def register_builtins(registry) -> None:
    """Register all evas (VENDOR) operator implementations."""
    from .evas import EvasBackend

    backend = EvasBackend()
    is_avail = backend.is_available

    impls = [
        OpImpl(
            op_name="gelu_and_mul",
            impl_id="vendor.evas",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.gelu_and_mul, is_avail),
            vendor="evas",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="fused_q_kv_rmsnorm",
            impl_id="vendor.evas",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.fused_q_kv_rmsnorm, is_avail),
            vendor="evas",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="compute_global_topk_indices_and_lens",
            impl_id="vendor.evas",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                backend.compute_global_topk_indices_and_lens, is_avail
            ),
            vendor="evas",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="combine_topk_swa_indices",
            impl_id="vendor.evas",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.combine_topk_swa_indices, is_avail),
            vendor="evas",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="flash_mla_with_kvcache",
            impl_id="vendor.evas",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.flash_mla_with_kvcache, is_avail),
            vendor="evas",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="fused_inv_rope_fp8_quant",
            impl_id="vendor.evas",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.fused_inv_rope_fp8_quant, is_avail),
            vendor="evas",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
            impl_id="vendor.evas",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                backend.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert,
                is_avail,
            ),
            vendor="evas",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="dequantize_and_gather_k_cache",
            impl_id="vendor.evas",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.dequantize_and_gather_k_cache, is_avail),
            vendor="evas",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="fused_indexer_q_rope_quant",
            impl_id="vendor.evas",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.fused_indexer_q_rope_quant, is_avail),
            vendor="evas",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="top_k_per_row_prefill",
            impl_id="vendor.evas",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.top_k_per_row_prefill, is_avail),
            vendor="evas",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="top_k_per_row_decode",
            impl_id="vendor.evas",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.top_k_per_row_decode, is_avail),
            vendor="evas",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="pack_seq_triton",
            impl_id="vendor.evas",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.pack_seq_triton, is_avail),
            vendor="evas",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="unpack_seq_triton",
            impl_id="vendor.evas",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.unpack_seq_triton, is_avail),
            vendor="evas",
            priority=BackendPriority.VENDOR,
        ),
        OpImpl(
            op_name="attention_backend",
            impl_id="vendor.evas",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.attention_backend, is_avail),
            vendor="evas",
            priority=BackendPriority.VENDOR,
        ),
    ]

    registry.register_many(impls)
