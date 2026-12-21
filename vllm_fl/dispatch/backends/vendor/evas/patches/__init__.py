# Copyright (c) 2026 BAAI. All rights reserved.
"""LPU operator patches.

Platform compatibility is installed first so it is available during patch
preflight. The compatibility shim and the preflighted operator patches share
one rollback boundary for bindings, registry entries and entry latches.
"""

from __future__ import annotations

import importlib
import logging
from typing import Any

logger = logging.getLogger(__name__)

# Order matters: gemm and block_table are installed before sampler, whose
# replacement relies on the operator paths already in place.
_PATCH_MODULES = (
    ("nonblocking_copy", "patch_nonblocking_copy"),
    ("v2_graph", "patch_v2_graph"),
    ("kv_cache_alloc", "patch_kv_cache_alloc"),
    ("kv_block_zero", "patch_kv_block_zero"),
    ("rms_norm_operands", "patch_rms_norm_operands"),
    ("rotary", "patch_rotary"),
    ("qwen3_next_qkv_gate", "patch_qwen3_next_qkv_gate"),
    ("qwen2_moe_gate", "patch_qwen2_moe_gate"),
    ("causal_conv1d", "patch_causal_conv1d"),
    ("gdn_fused_update", "patch_gdn_fused_update"),
    ("mamba_align", "patch_mamba_align"),
    ("mamba_num_accepted", "patch_mamba_num_accepted"),
    ("mamba_precopy", "patch_mamba_precopy"),
    ("mamba_postprocess_align", "patch_mamba_postprocess_align"),
    ("fla_cumsum", "patch_fla_cumsum"),
    ("gdn_prefill_evas", "patch_gdn_prefill_evas"),
    ("gdn_prefill_state", "patch_gdn_prefill_state"),
    ("vocab_embedding", "patch_vocab_embedding"),
    ("gemm", "patch_gemm"),
    ("block_table", "patch_block_table"),
    ("buffer_writes", "patch_buffer_writes"),
    ("rope_positions", "patch_rope_positions"),
    ("fp8_quant", "patch_fp8_quant"),
    ("fp8_block_kernel", "patch_fp8_block_kernel"),
    ("sampler", "patch_sampler"),
    ("input_batch", "patch_input_batch"),
    ("penalties", "patch_penalties"),
    ("structured_output", "patch_structured_output"),
    ("logit_bias", "patch_logit_bias"),
    ("bad_words", "patch_bad_words"),
    ("logprob", "patch_logprob"),
    ("kernel_warmup_guard", "patch_kernel_warmup_guard"),
    ("fp8_block_moe", "patch_fp8_block_moe_selector"),
    ("moe_weight_batch", "patch_moe_weight_batch"),
    ("mm_pos_embed", "patch_mm_pos_embed_host"),
    ("mm_attn", "patch_mm_attn"),
)

_applied = False
PATCH_ERRORS: dict[str, Exception] = {}


def _resolve_patch_entries() -> list[tuple[str, Any, Any]]:
    # Collect every missing or renamed entry before running operator patches.
    resolved: list[tuple[str, Any, Any]] = []
    failures: dict[str, Exception] = {}
    for module_name, fn_name in _PATCH_MODULES:
        try:
            mod = importlib.import_module(f"{__name__}.{module_name}")
            fn = getattr(mod, fn_name)
            if not callable(fn):
                raise TypeError(f"{module_name}.{fn_name} is not callable")
        except Exception as exc:  # noqa: BLE001 -- reported as a group below
            failures[module_name] = exc
            continue
        resolved.append((module_name, mod, fn))

    if failures:
        PATCH_ERRORS.update(failures)
        names = sorted(failures)
        logger.error("evas patch preflight failed: %s", names)
        raise RuntimeError(f"evas patch preflight failed: {names}") from failures[
            names[0]
        ]
    return resolved


def apply_evas_patches() -> None:
    """Install platform compatibility and operator patches transactionally."""
    if _applied:
        return
    from vllm.platforms import current_platform

    if current_platform.device_type != "lpu":
        return
    from . import _patch_utils

    mark = _patch_utils.undo_mark()
    current = "platform_compat"
    try:
        from .platform_compat import patch_platform_compat

        patch_platform_compat()
        current = None
        for current, mod, fn in _resolve_patch_entries():
            # Patch modules guard their entry point with a module-level latch
            # (``_PATCHED`` / ``_APPLIED``) or an idempotency marker on the
            # replacement callable.  A mid-group failure restores bindings and
            # latches; marker writes made through ``_patch_utils.mark_patched``
            # are restored too, so the retry promised by the all-or-nothing
            # contract starts clean.  Record module-level latches generically
            # here instead of one line per module.
            for flag in (n for n in vars(mod) if n.endswith(("_PATCHED", "_APPLIED"))):
                _patch_utils.record_binding(mod, flag)
            fn()
        current = "uva_compat"
        from .uva_compat import apply_uva_compat

        apply_uva_compat()
        current = None
    except Exception as exc:  # noqa: BLE001 -- restore and abort the group
        _patch_utils.undo_to(mark)
        if current is None:  # preflight already reported its failures
            raise
        PATCH_ERRORS[current] = exc
        logger.error("evas patch group aborted at %s", current)
        raise RuntimeError(
            f"evas patch group aborted at {current}; "
            "bindings, registry entries and patch latches restored"
        ) from exc
    globals()["_applied"] = True


_runtime_applied = False


def apply_evas_runtime_patches() -> None:
    """Install FlagGems guards transactionally before op-table binding."""
    if _runtime_applied:
        return
    from vllm.platforms import current_platform

    if current_platform.device_type != "lpu":
        return
    from . import _patch_utils

    mark = _patch_utils.undo_mark()
    current = "evas_triton_guard"
    try:
        for current, module_name, fn_name in (
            ("evas_triton_guard", "evas_triton_guard", "install_evas_triton_dense_guard"),
            ("sum_dtype_guard", "sum_dtype_guard", "install_evas_sum_dtype_guard"),
        ):
            mod = importlib.import_module(f"{__name__}.{module_name}")
            _patch_utils.record_binding(mod, "_APPLIED")
            if not getattr(mod, fn_name)():
                raise RuntimeError(
                    f"{module_name}.{fn_name} did not install its FlagGems guard"
                )
    except Exception as exc:  # noqa: BLE001 -- restore and abort the group
        _patch_utils.undo_to(mark)
        PATCH_ERRORS[current] = exc
        logger.error("evas runtime guard group aborted at %s", current)
        raise RuntimeError(
            f"evas runtime guard group aborted at {current}; "
            "bindings and patch latches restored"
        ) from exc
    globals()["_runtime_applied"] = True
