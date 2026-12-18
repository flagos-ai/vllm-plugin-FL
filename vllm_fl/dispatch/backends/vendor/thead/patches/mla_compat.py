# Copyright (c) 2026 BAAI. All rights reserved.

"""MLA enablement for the T-Head PPU backend.

Two pieces are missing for MLA on an empty vLLM build:

1. ``_C_cache_ops::concat_and_cache_mla`` only has a schema (registered by
   ``vllm_fl/ops/_C_ops_registry.py``) but no kernel, so the first decode
   step raises. ``impl/mla_cache.py`` binds a Triton implementation.
2. The MLA prefill selector only offers ``FLASH_ATTN``, whose availability
   probe requires ``vllm.vllm_flash_attn``. That extension is CUDA-only, so
   the selector raises "no MLA prefill backend". ``impl/mla_prefill.py``
   overrides it with the PPU FA3 bridge.

Both registrations are idempotent and only run when the thead backend is
available, so other platforms keep the upstream behaviour.
"""

from __future__ import annotations

from vllm.logger import init_logger

logger = init_logger(__name__)

_PREFILL_BACKEND_PATH = (
    "vllm_fl.dispatch.backends.vendor.thead.impl.mla_prefill."
    "TheadMLAPrefillBackend"
)


def install_mla_compat() -> None:
    """Bind the PPU MLA cache kernel and prefill backend."""
    from ..impl.mla_cache import register_concat_and_cache_mla

    register_concat_and_cache_mla()

    try:
        from vllm.v1.attention.backends.mla.prefill.registry import (
            MLAPrefillBackendEnum,
            register_mla_prefill_backend,
        )
    except ImportError:
        # vLLM 0.28 has no split MLA prefill backend; nothing to override.
        return

    register_mla_prefill_backend(
        MLAPrefillBackendEnum.FLASH_ATTN, _PREFILL_BACKEND_PATH
    )
