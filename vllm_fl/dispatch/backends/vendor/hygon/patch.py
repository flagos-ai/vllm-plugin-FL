# Copyright (c) 2026 BAAI. All rights reserved.

"""Install Hygon-specific vLLM compatibility hooks."""

from __future__ import annotations

import functools

from .patches.communication import patch_distributed, patch_rccl_optional_symbols
from .patches.kv_cache import patch_bind_kv_cache


def apply_hygon_patches() -> None:
    """Refresh Hygon KV binding aliases after runner imports."""
    patch_bind_kv_cache()


def apply_hygon_model_construction_patches() -> None:
    """Install Hygon hooks required before model layer construction."""
    from vllm.platforms import current_platform

    from .impl.mm_encoder_attention import register_mm_encoder_attention

    _patch_flaggems_replay_tuning()
    register_mm_encoder_attention()
    patch_distributed()
    if current_platform.dist_backend == "nccl":
        patch_rccl_optional_symbols()
    apply_hygon_patches()


def _patch_flaggems_replay_tuning() -> None:
    """Order FlagGems' replay warmup after work on the producer stream."""
    import torch

    try:
        from flag_gems.utils.libentry import LibTuner
    except ImportError:
        return

    original = LibTuner._bench
    if getattr(original, "_fl_hygon_stream_ordered", False):
        return

    @functools.wraps(original)
    def bench(self, *args, **kwargs):
        protocol = getattr(self, "benchmark_protocol", None)
        if getattr(protocol, "resolved_mode", None) == "replay":
            torch.cuda.current_stream().synchronize()
        return original(self, *args, **kwargs)

    bench._fl_hygon_stream_ordered = True
    LibTuner._bench = bench


__all__ = [
    "patch_bind_kv_cache",
    "apply_hygon_model_construction_patches",
    "apply_hygon_patches",
]
