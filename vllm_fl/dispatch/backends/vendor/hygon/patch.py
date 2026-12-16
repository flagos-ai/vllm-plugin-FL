# Copyright (c) 2026 BAAI. All rights reserved.

"""Install Hygon-specific vLLM compatibility hooks."""

from __future__ import annotations

from .patches.communication import patch_distributed, patch_rccl_optional_symbols
from .patches.kv_cache import patch_bind_kv_cache


def apply_hygon_patches() -> None:
    """Refresh Hygon KV binding aliases after runner imports."""
    patch_bind_kv_cache()


def apply_hygon_model_construction_patches() -> None:
    """Install Hygon hooks required before model layer construction."""
    from vllm.platforms import current_platform

    from .impl.mm_encoder_attention import register_mm_encoder_attention

    register_mm_encoder_attention()
    patch_distributed()
    if current_platform.dist_backend == "nccl":
        patch_rccl_optional_symbols()
    apply_hygon_patches()


__all__ = [
    "patch_bind_kv_cache",
    "apply_hygon_model_construction_patches",
    "apply_hygon_patches",
]
