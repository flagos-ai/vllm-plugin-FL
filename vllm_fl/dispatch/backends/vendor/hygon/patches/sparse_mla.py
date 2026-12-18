# Copyright (c) 2026 BAAI. All rights reserved.

"""Hygon HCU sparse MLA attention kernels for DeepSeek-V3.2 (DSA).

vLLM 0.32 serves sparse MLA through ``FlashMLASparseBackend``, whose kernels
come from the native FlashMLA extension (``vllm._flashmla_C``). The empty
vLLM 0.32 build used on HCU does not compile that extension, so the first
DeepSeek-V3.2 forward raises::

    RuntimeError: vllm._flashmla_C is not available ...

The FlagOS image ships a Triton equivalent prefill/decode kernel in
``flaggems_vllm.ops.flash_mla_sparse_fwd``. This module rebinds the backend
module's prefill kernel reference to it so the upstream
``FlashMLASparseBackend`` metadata handling, top-k index conversion, KV-cache
plumbing and graph capture support are reused as-is. Quantized ``fp8_ds_mla``
KV-cache paths still need the native ``flash_mla_with_kvcache`` kernel and its
``_C_cache_ops`` cache conversion operators, so they are left untouched.

FlagGems' tuned tile for that kernel requests 80 KiB of shared memory (above
the HCU 64 KiB limit) and its TLE variant uses primitives the HCU Triton
backend cannot lower, so this module pins the non-TLE kernel to a fitting
tile before use.

Removal condition: delete this module once vLLM ships a platform-agnostic
sparse MLA backend, or once the Hygon image builds ``vllm._flashmla_C``.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_INSTALLED = False
_TUNER_PATCHED = False

#: FlagGems switches its sparse MLA prefill kernel to a TLE (tensor-level
#: IR) implementation once ``topk`` is a multiple of 128. The HCU backend
#: cannot lower TLE pipe primitives, so keep the standard Triton kernel.
_TLE_ENV = "FLAGGEMS_FLASHMLA_SPARSE_TLE"


def _disable_tle_sparse_mla_kernel() -> None:
    value = os.environ.get(_TLE_ENV, "1").lower()
    if value in {"0", "false", "off", "no"}:
        return
    os.environ[_TLE_ENV] = "0"
    logger.info(
        "Hygon: disabling FlagGems' TLE sparse MLA kernel (%s=0) because the "
        "HCU backend does not support TLE pipe primitives",
        _TLE_ENV,
    )


def _configure_sparse_mla_kernel_for_hcu() -> None:
    """Pin the sparse MLA prefill tile to one that fits HCU shared memory.

    FlagGems' tuned configs use ``num_stages=2`` (80 KiB of shared memory),
    which exceeds the HCU 64 KiB per-program limit. ``num_stages=1`` with
    ``BK=32, BH=64`` compiles and matches the reference kernel; mutating the
    runtime tuner avoids modifying the installed FlagGems package.
    """
    global _TUNER_PATCHED
    if _TUNER_PATCHED:
        return
    try:
        import flaggems_vllm.ops.flashmla_sparse as fg_sparse
        import triton
    except Exception as exc:  # pragma: no cover - image without FlagGems
        logger.warning("Unable to configure FlagGems sparse MLA tile: %s", exc)
        return

    tuner = getattr(getattr(fg_sparse, "triton_flash_mla_sparse_fwd", None), "fn", None)
    if tuner is None or not hasattr(tuner, "configs"):
        logger.warning(
            "FlagGems sparse MLA tuner layout changed; keeping default tile configs"
        )
        return

    tuner.configs = [triton.Config({"BK": 32, "BH": 64}, num_warps=8, num_stages=1)]
    tuner.__dict__.pop("configs_hash", None)
    cache = getattr(tuner, "cache", None)
    if isinstance(cache, dict):
        cache.clear()
    _TUNER_PATCHED = True
    logger.info(
        "Hygon: pinned FlagGems sparse MLA prefill tile to BK=32, BH=64, "
        "num_stages=1 (fits HCU's 64 KiB shared-memory limit)"
    )


def _wrap_sparse_fwd(flaggems_fwd):
    """Adapt FlagGems' prefill kernel to vLLM's FlashMLA call contract.

    vLLM calls ``flash_mla_sparse_fwd(q, kv, indices, sm_scale, topk_length=,
    out=)`` where ``out`` is an optional preallocated workspace slice; FlagGems
    returns ``(output, max_logits, lse)`` and allocates ``output`` itself.
    """

    def sparse_fwd(
        q,
        kv,
        indices,
        sm_scale,
        d_v=512,
        attn_sink=None,
        topk_length=None,
        out=None,
    ):
        output, max_logits, lse = flaggems_fwd(
            q,
            kv,
            indices,
            sm_scale,
            d_v=d_v,
            attn_sink=attn_sink,
            topk_length=topk_length,
        )
        if out is not None:
            out.copy_(output)
            output = out
        return output, max_logits, lse

    return sparse_fwd


def install_sparse_mla_patches() -> bool:
    """Rebind the sparse MLA prefill kernel to FlagGems' Triton implementation.

    Returns True once the Hygon path is in place and False when FlagGems or the
    upstream sparse MLA backend is unavailable, leaving upstream behaviour
    untouched in that case. Idempotent.
    """
    global _INSTALLED
    if _INSTALLED:
        return True

    _disable_tle_sparse_mla_kernel()
    _configure_sparse_mla_kernel_for_hcu()

    try:
        from flaggems_vllm.ops import flash_mla_sparse_fwd
    except ImportError as exc:  # pragma: no cover - image without FlagGems
        logger.warning(
            "FlagGems' sparse MLA prefill kernel is unavailable (%s); "
            "DeepSeek-V3.2 on Hygon still requires vllm._flashmla_C",
            exc,
        )
        return False

    try:
        from vllm.v1.attention.backends.mla import flashmla_sparse
    except ImportError as exc:  # pragma: no cover - older vLLM layout
        logger.warning(
            "vLLM's sparse MLA backend module is unavailable (%s); "
            "sparse MLA on Hygon keeps the native FlashMLA path",
            exc,
        )
        return False

    flashmla_sparse.flash_mla_sparse_fwd = _wrap_sparse_fwd(flash_mla_sparse_fwd)
    _INSTALLED = True
    logger.info(
        "Hygon: the sparse MLA prefill kernel now runs on FlagGems' Triton "
        "implementation"
    )
    return True
