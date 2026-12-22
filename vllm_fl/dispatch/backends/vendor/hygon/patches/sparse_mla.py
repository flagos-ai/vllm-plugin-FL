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
plumbing and graph capture support are reused as-is.

Only the BF16 KV-cache path is supported on HCU. Quantized cache formats
(``fp8``, ``fp8_ds_mla``, ``nvfp4_ds_mla``) still require the native
``flash_mla_with_kvcache`` decode kernel and ``_C_cache_ops`` cache conversion
operators, so the platform rejects them during configuration and backend
selection instead of failing at the first attention call.

FlagGems' tuned tile for that kernel requests 80 KiB of shared memory (above
the HCU 64 KiB limit) and its TLE variant uses primitives the HCU Triton
backend cannot lower, so this module pins the non-TLE kernel to a fitting
tile before use. The runtime tuner/TLE override is temporary; the long-term
home for the HCU tile/TLE selection is FlagGems' operator-library device
configuration.

Removal condition: delete this module once vLLM ships a platform-agnostic
sparse MLA backend, or once the Hygon image builds ``vllm._flashmla_C``.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_STATE = {"installed": False}

#: FlagGems switches its sparse MLA prefill kernel to a TLE (tensor-level
#: IR) implementation once ``topk`` is a multiple of 128. The HCU backend
#: cannot lower TLE pipe primitives, so keep the standard Triton kernel.
_TLE_ENV = "FLAGGEMS_FLASHMLA_SPARSE_TLE"

#: Tile that fits HCU's 64 KiB per-program shared-memory limit. FlagGems'
#: tuned configs use ``num_stages=2`` (80 KiB shared memory) instead.
_HCU_TILE = {"BK": 32, "BH": 64}
_HCU_TILE_NUM_WARPS = 8
_HCU_TILE_NUM_STAGES = 1


def _normalize_dtype_name(dtype) -> str | None:
    if dtype is None:
        return None
    name = getattr(dtype, "name", None)
    text = (name if isinstance(name, str) else str(dtype)).strip().lower()
    if text.startswith("torch."):
        text = text[len("torch.") :]
    return {"bf16": "bfloat16"}.get(text, text)


def validate_sparse_mla_kv_cache_dtype(kv_cache_dtype, model_dtype=None) -> None:
    """Reject KV-cache configurations that HCU sparse MLA cannot serve.

    The HCU empty build only wires the BF16 sparse MLA kernel. Quantized cache
    formats require native decode/cache-conversion operators that are missing
    on HCU, so fail during configuration/backend selection. ``auto`` is
    accepted only when it resolves to BF16 for the model dtype.
    """
    raw = "auto" if kv_cache_dtype is None else str(kv_cache_dtype).strip().lower()
    if raw in {"auto", ""}:
        resolved = _normalize_dtype_name(model_dtype)
        if resolved != "bfloat16":
            raise NotImplementedError(
                "Hygon sparse MLA supports only a BF16 KV cache; "
                f"kv-cache-dtype={kv_cache_dtype!r} resolves to {resolved!r} "
                f"for model dtype {model_dtype!r}. Use a bfloat16 model with "
                "--kv-cache-dtype auto (or bfloat16)."
            )
        return
    if raw in {"bfloat16", "bf16"}:
        return
    raise NotImplementedError(
        "Hygon sparse MLA supports only a BF16 KV cache "
        f"(auto resolving to bfloat16, or bfloat16); got "
        f"kv-cache-dtype={kv_cache_dtype!r}. FP8/NVFP4 KV cache is not "
        "supported on HCU."
    )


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


def _build_hcu_tile_config(triton, tuner):
    """Validate the tuner layout and build the HCU tile before any mutation."""
    if tuner is None or not hasattr(tuner, "configs"):
        raise RuntimeError(
            "FlagGems sparse MLA tuner layout changed "
            "(expected triton_flash_mla_sparse_fwd.fn.configs)"
        )
    configs = tuner.configs
    if not isinstance(configs, (list, tuple)) or not configs:
        raise RuntimeError(
            "FlagGems sparse MLA tuner has no configs; refusing to replace "
            "the backend with unvalidated tile settings"
        )
    config_factory = getattr(triton, "Config", None)
    if config_factory is None:
        raise RuntimeError("triton.Config is unavailable")
    return config_factory(
        dict(_HCU_TILE),
        num_warps=_HCU_TILE_NUM_WARPS,
        num_stages=_HCU_TILE_NUM_STAGES,
    )


def _wrap_sparse_fwd(flaggems_fwd):
    """Adapt FlagGems' prefill kernel to vLLM's FlashMLA call contract.

    vLLM's locked BF16 TP4 path pads query heads to a multiple of 64 and calls
    this function with ``out=None``; the ``out`` copy branch below is a
    defensive compatibility path for callers that pass a preallocated
    workspace slice. When ``out`` is provided, the kernel result is copied in
    place and ``out`` itself is returned (the first return value aliases
    ``out``).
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

    Validate every dependency and the tuner tile layout before changing shared
    process state. If applying the env/TLE or tuner changes fails, restore the
    original environment and tuner state and return False. Idempotent.
    """
    if _STATE["installed"]:
        return True

    try:
        import flaggems_vllm.ops.flashmla_sparse as fg_sparse
        import triton
        from flaggems_vllm.ops import flash_mla_sparse_fwd

        from vllm.v1.attention.backends.mla import flashmla_sparse
    except ImportError as exc:  # pragma: no cover - image without dependencies
        logger.warning(
            "Hygon sparse MLA dependencies are unavailable (%s); "
            "DeepSeek-V3.2 on Hygon still requires vllm._flashmla_C",
            exc,
        )
        return False

    tuner = getattr(getattr(fg_sparse, "triton_flash_mla_sparse_fwd", None), "fn", None)
    try:
        tile_config = _build_hcu_tile_config(triton, tuner)
    except Exception as exc:
        logger.warning(
            "Hygon sparse MLA patch not installed; keeping upstream FlashMLA "
            "behaviour: %s",
            exc,
        )
        return False

    old_tle_present = _TLE_ENV in os.environ
    old_tle = os.environ.get(_TLE_ENV)
    old_configs = tuner.configs
    tuner_dict = getattr(tuner, "__dict__", {})
    had_configs_hash = "configs_hash" in tuner_dict
    old_configs_hash = tuner_dict.get("configs_hash")
    cache = getattr(tuner, "cache", None)
    old_cache = dict(cache) if isinstance(cache, dict) else None

    try:
        _disable_tle_sparse_mla_kernel()
        tuner.configs = [tile_config]
        tuner_dict.pop("configs_hash", None)
        if isinstance(cache, dict):
            cache.clear()
        flashmla_sparse.flash_mla_sparse_fwd = _wrap_sparse_fwd(flash_mla_sparse_fwd)
    except Exception as exc:
        if old_tle_present:
            os.environ[_TLE_ENV] = old_tle  # type: ignore[assignment]
        else:
            os.environ.pop(_TLE_ENV, None)
        tuner.configs = old_configs
        if had_configs_hash:
            tuner_dict["configs_hash"] = old_configs_hash
        else:
            tuner_dict.pop("configs_hash", None)
        if isinstance(cache, dict) and old_cache is not None:
            cache.clear()
            cache.update(old_cache)
        logger.warning("Hygon sparse MLA patch rolled back: %s", exc)
        return False

    _STATE["installed"] = True
    logger.info(
        "Hygon: the sparse MLA prefill kernel now runs on FlagGems' Triton "
        "implementation (BF16 KV cache only)"
    )
    return True
