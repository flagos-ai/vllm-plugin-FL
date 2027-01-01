# Copyright (c) 2026 BAAI. All rights reserved.

"""MLA enablement for the T-Head PPU backend.

Two pieces are missing for MLA on an empty vLLM build:

1. ``_C_cache_ops::concat_and_cache_mla`` and
   ``_C_cache_ops::gather_and_maybe_dequant_cache`` only have schemas
   (registered by ``vllm_fl/ops/_C_ops_registry.py``) but no kernels, so the
   first MLA cache write/read raises. ``impl/mla_cache.py`` binds Triton
   implementations only where the dispatcher has no executable kernel.
2. The MLA prefill selector only offers ``FLASH_ATTN``, whose availability
   probe requires ``vllm.vllm_flash_attn``. That extension is CUDA-only, so
   the selector raises "no MLA prefill backend". ``impl/mla_prefill.py``
   overrides it with the PPU FA3 bridge.

This installation is deliberately invoked only from MLA-specific entry points
(``TheadBackend.attention_backend(use_mla=True)`` and the platform MLA prefill
selector). Dense MHA registration must stay independent so an MLA failure
cannot remove the existing ``vendor.thead`` FA3 route.
"""

from __future__ import annotations

from vllm.logger import init_logger

logger = init_logger(__name__)

_PREFILL_BACKEND_PATH = (
    "vllm_fl.dispatch.backends.vendor.thead.impl.mla_prefill.TheadMLAPrefillBackend"
)
_STATE = {"installed": False}


def install_mla_compat() -> None:
    """Bind the PPU MLA cache kernels and prefill backend."""
    from ..impl.mla_cache import register_mla_cache_ops

    register_mla_cache_ops()

    if _STATE["installed"]:
        return

    try:
        from vllm.v1.attention.backends.mla.prefill.registry import (
            MLAPrefillBackendEnum,
            register_mla_prefill_backend,
        )
    except ImportError:
        # vLLM 0.28 has no split MLA prefill backend; nothing to override.
        _STATE["installed"] = True
        return

    register_mla_prefill_backend(
        MLAPrefillBackendEnum.FLASH_ATTN, _PREFILL_BACKEND_PATH
    )
    _STATE["installed"] = True
