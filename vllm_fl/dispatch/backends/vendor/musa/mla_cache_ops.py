"""MLA KV-cache operators that the empty vLLM build cannot serve on MUSA.

``vllm._C`` is not compiled for MUSA, so ``_C_cache_ops::concat_and_cache_mla``
has no ``PrivateUse1`` kernel and MLA layer initialization aborts with::

    NotImplementedError: Could not run '_C_cache_ops::concat_and_cache_mla'
    with arguments from the 'musa' backend.

The operator only writes the concatenated latent vector into the paged KV cache,
so a small PyTorch implementation is enough to keep the MLA path functional.

Remove this module once vLLM ships a device-independent implementation, or once
the plugin is built with a native MUSA kernel for this operator.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

_library = None


def concat_and_cache_mla(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str,
    scale: torch.Tensor,
) -> None:
    """Write ``cat(kv_c, k_pe)`` into ``kv_cache`` at ``slot_mapping``."""
    if kv_cache_dtype not in ("auto", "", None):
        raise NotImplementedError(
            f"concat_and_cache_mla on MUSA does not support kv_cache_dtype="
            f"{kv_cache_dtype}; use --kv-cache-dtype auto"
        )

    rows = kv_cache.view(-1, kv_cache.shape[-1])
    k_pe_flat = k_pe.reshape(k_pe.shape[0], -1)
    latent = kv_c.shape[-1]
    if latent + k_pe_flat.shape[-1] != rows.shape[-1]:
        raise ValueError(
            f"concat_and_cache_mla shape mismatch: kv_c={tuple(kv_c.shape)} "
            f"k_pe={tuple(k_pe.shape)} kv_cache row={rows.shape[-1]}"
        )

    slot_mapping = slot_mapping.to(torch.long)
    # Padded tokens carry slot -1, which the upstream kernels skip; writing it
    # through would land on the last cache row (Python negative indexing).
    valid = slot_mapping >= 0
    slots = slot_mapping[valid]
    rows[slots, :latent] = kv_c[valid]
    rows[slots, latent:] = k_pe_flat[valid].to(kv_cache.dtype)


def register_mla_cache_ops() -> None:
    """Register the MUSA kernels for ``_C_cache_ops`` MLA operators."""
    global _library
    if _library is not None:
        return
    try:
        import vllm._C  # noqa: F401

        return
    except (ImportError, OSError):
        pass

    try:
        lib = torch.library.Library("_C_cache_ops", "FRAGMENT")
    except Exception:
        logger.exception("Failed to open _C_cache_ops fragment for MUSA")
        return

    lib.impl("concat_and_cache_mla", concat_and_cache_mla, "PrivateUse1")
    logger.info("Registered _C_cache_ops::concat_and_cache_mla for MUSA")

    # Keep the Library object alive; dropping it removes the registrations.
    _library = lib
