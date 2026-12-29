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

    op_names = (
        "gelu_and_mul",
        "attention_backend",
    )
    impls = [
        OpImpl(
            op_name=op_name,
            impl_id="vendor.evas",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(getattr(backend, op_name), is_avail),
            vendor="evas",
            priority=BackendPriority.VENDOR,
        )
        for op_name in op_names
    ]

    registry.register_many(impls)
