# Copyright (c) 2026 BAAI. All rights reserved.

"""
Thead (PPU) backend operator registrations.

This module registers VENDOR (thead) implementations for the dispatch system.
"""

from __future__ import annotations

import functools

from vllm_fl.dispatch.types import BackendImplKind, BackendPriority, OpImpl


def _bind_is_available(fn, is_available_fn):
    """Wrap a function and bind _is_available attribute for OpImpl."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    wrapper._is_available = is_available_fn
    return wrapper


def register_builtins(registry) -> None:
    """
    Register all thead (PPU) VENDOR operator implementations.

    Only attention is vendor-specific. Shared operators are registered by
    the FlagGems and reference backends; the FA3 wheel is loaded lazily.

    Args:
        registry: Registry to register into
    """
    from .thead import TheadBackend

    backend = TheadBackend()
    is_avail = backend.is_available

    if backend.is_available():
        # MLA needs a cache kernel and a prefill backend that an empty vLLM
        # build does not provide; bind them before any model layer is built.
        from .patches.mla_compat import install_mla_compat

        install_mla_compat()

    impls = [
        OpImpl(
            op_name="attention_backend",
            impl_id="vendor.thead",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.attention_backend, is_avail),
            vendor="thead",
            priority=BackendPriority.VENDOR,
        ),
    ]

    registry.register_many(impls)
