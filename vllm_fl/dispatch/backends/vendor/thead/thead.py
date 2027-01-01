# Copyright (c) 2026 BAAI. All rights reserved.

"""
Thead backend implementation.

This backend provides operator implementations for T-Head PPU accelerators.
For attention, it uses the flash_attn_3 wheel (FA3) for better performance
on CC 8.0 devices.
"""

from __future__ import annotations

import torch

from vllm_fl.dispatch.backends.base import Backend

_SUPPORTED_MLA_KV_CACHE_DTYPES = {
    None,
    "",
    "auto",
    "fp16",
    "float16",
    "bf16",
    "bfloat16",
}


def validate_mla_kv_cache_dtype(kv_cache_dtype: str | None) -> None:
    """Reject quantized KV-cache dtypes before T-Head MLA backend selection.

    Upstream ``TRITON_MLA`` declares ``fp8``/``fp8_e4m3`` support, while the
    T-Head MLA cache read/write path only handles non-quantized caches. Fail
    during selection instead of at the first cache write.
    """
    if kv_cache_dtype not in _SUPPORTED_MLA_KV_CACHE_DTYPES:
        raise NotImplementedError(
            "T-Head MLA supports only non-quantized KV cache dtypes "
            f"(auto/fp16/bf16), got {kv_cache_dtype!r}. "
            "Use --kv-cache-dtype auto."
        )


class TheadBackend(Backend):
    """
    Thead (PPU) backend for operator implementations.

    This backend provides the PPU FA3 attention bridge. Shared operators use
    the FlagGems and PyTorch reference paths selected by the dispatch policy.
    """

    _available: bool | None = None

    @property
    def name(self) -> str:
        return "thead"

    @property
    def vendor(self) -> str | None:
        return "thead"

    def is_available(self) -> bool:
        """
        Check if thead (PPU) hardware is available.

        Detection is based on the PPU_SDK environment variable
        (same logic as FlagGems DeviceDetector).
        """
        if TheadBackend._available is None:
            try:
                if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
                    TheadBackend._available = False
                    return False

                from vllm.platforms import current_platform

                vendor_name = getattr(current_platform, "vendor_name", None)
                if vendor_name == "thead":
                    TheadBackend._available = True
                else:
                    # Fallback: check PPU_SDK env var
                    import os

                    TheadBackend._available = "PPU_SDK" in os.environ
            except Exception:
                TheadBackend._available = False
        return TheadBackend._available

    # ==================== Operator Implementations ====================

    def attention_backend(self, use_mla: bool = False, use_sparse: bool = False) -> str:
        """
        Get the attention backend class path for PPU.

        Dense MHA uses the TheadFlashAttentionBackend (FA3 wheel). MLA models
        use upstream's portable Triton MLA backend, because the PPU FA3 bridge
        is dense-only and cannot handle the 576-wide MLA head.

        Args:
            use_mla: Whether to use Multi-head Latent Attention (MLA)
            use_sparse: Whether to use Deepseek Sparse Attention (DSA)

        Returns:
            Fully qualified class path string
        """
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        if use_sparse:
            # DSA needs sparse MLA kernels that neither the PPU FA3 bridge nor
            # upstream Triton MLA provide. Reject instead of silently routing
            # a sparse model to a dense backend.
            raise NotImplementedError(
                "Sparse MLA (DSA) is not implemented for T-Head PPU yet."
            )

        if use_mla:
            if self.is_available():
                # Install MLA-only cache kernels and the MLA prefill backend
                # here rather than during generic vendor registration, so an
                # MLA import/registration failure cannot remove dense MHA's
                # FA3 route.
                from .patches.mla_compat import install_mla_compat

                install_mla_compat()
            # Upstream Triton MLA is platform agnostic (no CUDA-only kernels
            # and no compute-capability gate), so it runs on PPU via FlagTree
            # Triton. FLASH_ATTN would mis-handle the MLA head layout.
            return AttentionBackendEnum.TRITON_MLA.get_path()

        return (
            "vllm_fl.dispatch.backends.vendor.thead.impl.attention."
            "TheadFlashAttentionBackend"
        )
