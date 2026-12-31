# Copyright (c) 2026 BAAI. All rights reserved.

"""Hygon backend operator registrations.

Only ``attention_backend`` is registered: every other operator keeps using the
FlagGems / reference implementations that the validated workload exercises.
"""

from __future__ import annotations

import functools
import logging

from vllm_fl.dispatch.types import BackendImplKind, BackendPriority, OpImpl

logger = logging.getLogger(__name__)


def _bind_is_available(fn, is_available_fn):
    """Bind ``_is_available`` so ``OpImpl.is_available()`` can probe the vendor."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    wrapper._is_available = is_available_fn
    return wrapper


def register_builtins(registry) -> None:
    """Register the Hygon (VENDOR) operator implementations."""
    from .hygon import HygonBackend

    backend = HygonBackend()
    is_avail = backend.is_available

    impls = [
        OpImpl(
            op_name="attention_backend",
            impl_id="vendor.hygon",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.attention_backend, is_avail),
            vendor="hygon",
            priority=BackendPriority.VENDOR,
        ),
    ]

    registry.register_many(impls)
