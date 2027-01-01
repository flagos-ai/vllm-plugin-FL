# Copyright (c) 2026 BAAI. All rights reserved.

"""MLA cache/query operators for the Hygon HCU empty build.

``vllm._C`` is not compiled for HCU, so the ``_C_cache_ops`` kernels that the
MLA layer calls have no CUDA kernel and the first cache update aborts with::

    NotImplementedError: Could not run '_C_cache_ops::concat_and_cache_mla'
    with arguments from the 'CUDA' backend.

The FlagOS image ships equivalent Triton kernels in ``flaggems_vllm.ops``, so
this module registers them for the CUDA dispatch key that HCU tensors carry.
Only ops whose CUDA kernel is missing are registered, so a build that ships
native kernels keeps them.

Removal condition: delete this module once the plugin is built with native HCU
kernels for these operators, or once vLLM provides device-independent
implementations.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

#: ``_C_cache_ops`` operator -> ``flaggems_vllm.ops`` kernel with the same
#: argument contract.
_KERNELS = (
    "concat_and_cache_mla",
    "concat_mla_q",
)

_STATE = {"library": None}


def _needs_cuda_kernel(op_name: str) -> bool:
    qualified = f"_C_cache_ops::{op_name}"
    try:
        return not torch._C._dispatch_has_kernel_for_dispatch_key(qualified, "CUDA")
    except Exception:  # pragma: no cover - op not declared by this vLLM build
        return True


def register_mla_cache_ops() -> bool:
    """Register FlagGems' MLA kernels for the CUDA dispatch key.

    Returns True once every kernel is registered (or was already provided),
    and False when FlagGems is unavailable so upstream behaviour stays
    untouched. Idempotent.
    """
    if _STATE["library"] is not None:
        return True

    try:
        import flaggems_vllm.ops as fl_ops
    except ImportError as exc:  # pragma: no cover - image without FlagGems
        logger.warning(
            "FlagGems' MLA kernels are unavailable (%s); MLA cache updates "
            "keep failing on this Hygon build",
            exc,
        )
        return False

    kernels = {}
    for op_name in _KERNELS:
        kernel = getattr(fl_ops, op_name, None)
        if kernel is None:
            logger.warning("FlagGems provides no %s kernel for Hygon", op_name)
            return False
        kernels[op_name] = kernel

    lib = torch.library.Library("_C_cache_ops", "FRAGMENT")
    registered = []
    for op_name, kernel in kernels.items():
        if _needs_cuda_kernel(op_name):
            lib.impl(op_name, kernel, "CUDA")
            registered.append(op_name)

    # Keep the Library object alive; dropping it removes the registrations.
    _STATE["library"] = lib

    logger.info(
        "Hygon: _C_cache_ops MLA operators now run on FlagGems' Triton "
        "kernels (registered: %s)",
        registered or "none, already provided",
    )
    return True
