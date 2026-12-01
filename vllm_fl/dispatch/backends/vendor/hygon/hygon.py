# Copyright (c) 2026 BAAI. All rights reserved.

"""Hygon (DCU) vendor backend for the FL dispatch layer.

Only the MLA attention selection is owned here. Non-MLA attention stays on the
FlagGems path that the validated Qwen3.6 (GQA) workload already uses, so this
backend raises ``NotImplementedError`` for it and lets dispatch fall through to
the next implementation instead of silently changing the validated path.
"""

from __future__ import annotations

from vllm_fl.dispatch.backends.base import Backend

_MLA_BACKEND_PATH = (
    "vllm_fl.dispatch.backends.vendor.hygon.impl.attention.mla.HygonMLABackend"
)


class HygonBackend(Backend):
    """Vendor backend that only routes MLA attention to the Hygon path."""

    _available: bool | None = None

    @property
    def name(self) -> str:
        return "hygon"

    @property
    def vendor(self) -> str | None:
        return "hygon"

    def is_available(self) -> bool:
        """Available only on the Hygon platform of this plugin."""
        if HygonBackend._available is None:
            try:
                from vllm.platforms import current_platform

                HygonBackend._available = (
                    getattr(current_platform, "vendor_name", None) == "hygon"
                )
            except Exception:
                HygonBackend._available = False
        return HygonBackend._available

    def attention_backend(self, use_mla: bool = False, use_sparse: bool = False) -> str:
        """Return the attention backend class path for Hygon.

        Args:
            use_mla: Whether to use Multi-head Latent Attention (MLA)
            use_sparse: Whether to use Deepseek Sparse Attention (DSA)

        Returns:
            Fully qualified class path of the Hygon MLA backend.

        Raises:
            NotImplementedError: For non-MLA attention (FlagGems keeps serving
                it) and for sparse MLA, which has no Hygon implementation yet.
        """
        if use_sparse:
            raise NotImplementedError(
                "Hygon does not implement sparse (DSA) MLA yet."
            )
        if not use_mla:
            raise NotImplementedError(
                "Hygon vendor backend only provides the MLA attention path; "
                "non-MLA attention stays on FlagGems."
            )
        return _MLA_BACKEND_PATH
