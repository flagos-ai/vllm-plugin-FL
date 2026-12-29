# Copyright (c) 2026 BAAI. All rights reserved.
"""Evas (LPU) backend implementation."""

from __future__ import annotations

import torch

from vllm_fl.dispatch.backends.base import Backend

# === vLLM enum-slot registration ===
# Populates the SECOND attention-backend registry (the vLLM enum-slot registry),
# distinct from the dispatch OpRegistry. vLLM's Attention.__init__ does
# ``Attention.backend = AttentionBackendEnum[backend.get_name()]``, and the LPU
# backends' get_name() == "custom", so AttentionBackendEnum.CUSTOM must be bound
# to the LPU backend class path. The binding lives in the vendor backend so it
# ships with the backend rather than with the plugin-level files.
_backends_registered = False


def register_attention_backends() -> None:
    """Bind the LPU GQA attention backend under AttentionBackendEnum.CUSTOM.

    Idempotent. No-op off LPU (gated by is_available so the enum slot is left
    untouched on CUDA/NPU/etc.). GQA is the only attention backend this branch
    provides; MLA is rejected at selection time.
    """
    if _backends_registered:
        return
    if not EvasBackend().is_available():
        return
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )

    register_backend(
        AttentionBackendEnum.CUSTOM,
        "vllm_fl.dispatch.backends.vendor.evas.impl.attention."
        "attention.EvasAttentionBackend",
    )
    globals()["_backends_registered"] = True


class EvasBackend(Backend):
    """Evas LPU backend for operator implementations.

    On evas/LPU, FlagGems is enabled by default for the evas-safe op whitelist
    (see vllm_fl.utils.use_flaggems), and no CUDA vendor backend is available.
    This backend provides the LPU attention backend class path via dispatch
    and supports native segmented LPUGraph FULL_DECODE_ONLY capture.
    """

    _available: bool | None = None

    @property
    def name(self) -> str:
        return "evas"

    @property
    def vendor(self) -> str | None:
        return "evas"

    def is_available(self) -> bool:
        """Check if EVAS hardware and libraries are available."""
        if EvasBackend._available is None:
            if torch.lpu.is_available() and torch.lpu.device_count() > 0:
                EvasBackend._available = True
            else:
                EvasBackend._available = False
        return EvasBackend._available

    # ==================== Operator Implementations ====================
    def gelu_and_mul(self, obj, x: torch.Tensor) -> torch.Tensor:
        """GELU activation followed by element-wise multiplication.

        Args:
            obj: The calling obj (for interface consistency)
            x: Input tensor of shape [..., 2*d]

        Returns:
            Output tensor of shape [..., d]
        """
        from .impl.activation import gelu_and_mul_evas

        return gelu_and_mul_evas(obj, x)

    def attention_backend(self, use_mla: bool = False, use_sparse: bool = False) -> str:
        """Return the LPU attention backend class path.

        GQA path (Qwen3 etc.): FlagGems-vLLM EVAS Triton
        ``flash_attn_varlen_func`` for prefill and paged decode. MLA is not
        implemented on this branch, so requesting it is rejected here instead
        of resolving to a module that does not exist.

        Also binds the vLLM enum-slot registry (register_attention_backends) on
        first call — mirrors vendor/metax/metax.py:attention_backend calling
        register_attention_backends() before returning the path. Both registries
        must be populated for vLLM's Attention.__init__ to succeed.

        Args:
            use_mla: Whether Multi-head Latent Attention is requested.
            use_sparse: Whether sparse attention is requested (unused on LPU).

        Returns:
            Fully qualified class path string for vLLM's AttentionBackendEnum.
        """
        # Bind AttentionBackendEnum.CUSTOM before returning (metax pattern).
        register_attention_backends()
        if use_mla:
            raise ValueError(
                "MLA attention is not supported by the evas backend on this "
                "branch; no EvasMLABackend implementation is shipped"
            )
        if use_sparse:
            raise ValueError("use_sparse=True requires use_mla=True.")
        return (
            "vllm_fl.dispatch.backends.vendor.evas.impl.attention."
            "attention.EvasAttentionBackend"
        )
