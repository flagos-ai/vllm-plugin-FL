# Copyright (c) 2026 BAAI. All rights reserved.

"""
MUSA backend operator registrations.

This module registers all VENDOR (MUSA) implementations.
"""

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
    """
    Register all MUSA (VENDOR) operator implementations.

    Args:
        registry: Registry to register into
    """
    from .mla_cache_ops import register_mla_cache_ops
    from .musa import MusaBackend
    from .patch import apply_musa_patches

    apply_musa_patches()
    # MLA KV-cache ops live in the native vllm._C extension, which MUSA does
    # not build; register PyTorch implementations for the PrivateUse1 key.
    register_mla_cache_ops()

    backend = MusaBackend()
    is_avail = backend.is_available

    impls = [
        # Activation
        OpImpl(
            op_name="silu_and_mul",
            impl_id="vendor.musa",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.silu_and_mul, is_avail),
            vendor="musa",
            priority=BackendPriority.VENDOR,
        ),
        # Normalization
        OpImpl(
            op_name="rms_norm",
            impl_id="vendor.musa",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.rms_norm, is_avail),
            vendor="musa",
            priority=BackendPriority.VENDOR,
        ),
        # Rotary Embedding
        OpImpl(
            op_name="rotary_embedding",
            impl_id="vendor.musa",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.rotary_embedding, is_avail),
            vendor="musa",
            priority=BackendPriority.VENDOR,
        ),
        # Attention Backend
        OpImpl(
            op_name="attention_backend",
            impl_id="vendor.musa",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.attention_backend, is_avail),
            vendor="musa",
            priority=BackendPriority.VENDOR,
        ),
    ]

    registry.register_many(impls)
