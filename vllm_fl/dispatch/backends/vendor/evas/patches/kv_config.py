# Copyright (c) 2026 BAAI. All rights reserved.
"""Emit standalone per-layer KV cache buffers instead of one packed pool.

vLLM's packed planner gives every layer a page-strided window of one shared
pool; on LPU any strict sub-interval access of such a window is staged as the
whole backing, so a single insert costs a pool-sized round trip. This patch
rebinds the planner to keep the block count and total bytes identical and
change only each tensor's shape: one independent buffer per (page_size, slot)
-- upstream's own unpacked form. The rewrite is all-or-nothing.

"""

from __future__ import annotations

import os
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

# Name used in VLLM_FL_LPU_DISABLE_PATCHES.
PATCH_NAME = "kv_config_unpacked"

# A/B escape hatch: 1 restores the upstream packed planner.
_ENV_PACKED = "VLLM_FL_KV_CONFIG_PACKED"

# Idempotency marker on vllm.v1.core.kv_cache_utils.
_INSTALLED_ATTR = "_vllm_fl_kv_config_unpacked"


def _user_disabled() -> bool:
    # EvasConfig, not a second read of the variable: it owns the disable list
    # (both the plural and the singular spelling), and the registry that
    # installs this patch from the worker side already goes through it. Reading
    # the plural here alone made the singular alias silently ineffective on the
    # EngineCore side, which is the side that decides the layout.
    from ..config import disabled_patches

    return PATCH_NAME in disabled_patches()


def _packed_requested() -> bool:
    return os.environ.get(_ENV_PACKED, "0") == "1"


def plan_unpacked(
    kcu: Any,
    orig: Any,
    vllm_config: Any,
    kv_cache_groups: Any,
    available_memory: int,
):
    """``orig``'s plan with each layer given its own buffer.

    ``orig`` is called first so the block count, the reservation policy
    (``may_override_num_blocks``) and — crucially — whether upstream packs at
    all stay upstream's decision.  Only the per-tensor shape is rewritten, and
    the rewrite is validated against the packed plan before it is returned.
    """
    num_blocks, packed = orig(vllm_config, kv_cache_groups, available_memory)
    if not any(t.block_stride > 0 for t in packed):
        return num_blocks, packed  # upstream did not pack; nothing to undo

    # Ground truth for the per-slot page size: the same helper upstream used to
    # build the packed plan, so the two cannot drift apart silently.
    buckets = kcu._bucket_layers_by_page_size(kv_cache_groups)
    tensors = [
        kcu.KVCacheTensor(size=ps * num_blocks, shared_by=list(slot))
        for ps, slots in buckets.items()
        for slot in slots
    ]

    # Order-insensitive: the buffer order in the plan only decides allocation
    # order, while the layer-to-buffer association (``shared_by``) is what the
    # worker keys on.  An upstream reordering must not fail the run; a mapping
    # change must.
    def _mapping(plan):
        return sorted(tuple(t.shared_by) for t in plan)

    if _mapping(tensors) != _mapping(packed):
        raise RuntimeError(
            "LPU unpacked KV config: layer-to-buffer mapping diverged from the "
            f"packed plan (unpacked={_mapping(tensors)}, "
            f"packed={_mapping(packed)})"
        )
    strides = {t.block_stride for t in packed}
    if len(strides) != 1:
        # Not a shape this patch understands; refusing beats guessing at which
        # stride is the block size.
        raise RuntimeError(
            "LPU unpacked KV config: packed plan has inconsistent "
            f"block_stride values {sorted(strides)}"
        )
    packed_total = strides.pop() * num_blocks
    unpacked_total = sum(t.size for t in tensors)
    if unpacked_total != packed_total:
        raise RuntimeError(
            "LPU unpacked KV config: total bytes changed "
            f"({unpacked_total} != {packed_total})"
        )
    logger.info(
        "[kv-config] KV cache layout: %d buffer(s), %d blocks, %.2f GiB total "
        "(packed pool -> per-(page_size, slot) buffers)",
        len(tensors),
        num_blocks,
        unpacked_total / 2**30,
    )
    return num_blocks, tensors


def _groups_with_mamba(kv_cache_groups) -> bool:
    """True when any shard of the plan carries mamba state.

    ``UniformTypeKVCacheSpecs`` merges same-shaped layers into one group and
    keeps the per-layer specs in a dict, so a mamba group can hide one level
    down; both spellings are checked.
    """
    from vllm.v1.kv_cache_interface import MambaSpec, UniformTypeKVCacheSpecs

    def _mamba(spec) -> bool:
        if isinstance(spec, MambaSpec):
            return True
        if isinstance(spec, UniformTypeKVCacheSpecs):
            return any(isinstance(s, MambaSpec) for s in spec.kv_cache_specs.values())
        return False

    return any(_mamba(group.kv_cache_spec) for group in kv_cache_groups)


def _guard_packed_mamba(orig):
    """Refuse a packed plan that would carry mamba state.

    The reshape step builds a mamba state as a view starting at byte 0 of the
    layer tensor and stepping by that layer's own page size, while a packed
    plan gives every (page_size, slot) tensor its own ``offset`` inside one
    shared backing and steps by the whole backing block (``KVCacheTensor``
    ``offset`` / ``block_stride``, see vLLM's ``_get_kv_cache_config_packed``).
    On a packed plan the states would therefore address another slot's bytes.

    The attention branch of the reshape takes the packing tuple and honours it;
    the mamba branch has no equivalent, so a packed plan containing mamba layers
    is refused here -- at plan time, before any allocation -- instead of being
    silently mis-addressed.  Installed only on the two arms that keep the
    packer (the A/B knob and the disable list); the default path emits
    per-(page_size, slot) buffers and never packs.
    """
    if getattr(orig, "_fl_packed_mamba_guard", False):
        return orig

    def _guarded(vllm_config, kv_cache_groups, available_memory):
        num_blocks, tensors = orig(vllm_config, kv_cache_groups, available_memory)
        if any(t.block_stride > 0 for t in tensors) and _groups_with_mamba(
            kv_cache_groups
        ):
            raise NotImplementedError(
                "packed KV cache plan with mamba layers is not supported on "
                "LPU: the mamba state views do not honour "
                "KVCacheTensor.offset/block_stride, so they would read and "
                "write another slot's bytes. Run with the unpacked planner "
                "(VLLM_FL_KV_CONFIG_PACKED=0 and the kv_config_unpacked patch "
                "enabled) or exclude the mamba layers from the packed plan"
            )
        return num_blocks, tensors

    _guarded._fl_packed_mamba_guard = True
    # The planner underneath, so the unpacked install can still reach it: this
    # wrapper sits on the module symbol, and the unpacked path calls the symbol
    # it finds (plan_unpacked calls whatever it is handed).
    _guarded._fl_packed_mamba_guard_orig = orig
    return _guarded


def _install_packed_mamba_guard(kcu: Any, orig: Any) -> None:
    """Put the guard on the packer an arm is keeping.

    Both spellings are rebound for the same reason as in the unpacked path: a
    call site that imported ``_get_kv_cache_config_deepseek_v4`` would otherwise
    keep the unguarded planner.  Idempotency is decided on the symbol the module
    currently holds, not on ``orig``: ``orig`` is deliberately the planner
    *under* a guard, so testing it would stack a wrapper per call.
    """
    current = getattr(kcu, "_get_kv_cache_config_packed", None)
    if orig is None or getattr(current, "_fl_packed_mamba_guard", False):
        return
    kcu._get_kv_cache_config_packed = _guard_packed_mamba(orig)
    kcu._get_kv_cache_config_deepseek_v4 = kcu._get_kv_cache_config_packed


def apply_kv_config_unpacked() -> bool | None:
    """Rebind the packed KV cache planner to the unpacked one.

    Idempotent; repeated calls from any process are safe.  Returns True when
    the rebind is in place, None when it was intentionally not installed (the
    knob is off or the A/B packed arm is requested -- both log their reason),
    and False only when the target symbol is missing.  The patch registry
    treats False as a declined install, so a knob must not report that way.
    """
    try:
        from vllm.v1.core import kv_cache_utils as kcu
    except ImportError:  # pragma: no cover -- vllm without a packed planner
        return False
    if getattr(kcu, _INSTALLED_ATTR, False):
        return True

    planner = getattr(kcu, "_get_kv_cache_config_packed", None)
    # Look under the guard: a packed arm may have left its wrapper on the module
    # symbol earlier in this process, and plan_unpacked calls whatever it is
    # handed -- the mamba refusal must not fire on the path that rewrites the
    # plan into per-(page_size, slot) buffers anyway.
    orig = getattr(planner, "_fl_packed_mamba_guard_orig", planner)
    if _user_disabled():
        logger.info(
            "[kv-config] unpacked KV layout disabled by "
            "VLLM_FL_LPU_DISABLE_PATCHES; keeping the upstream packed pool"
        )
        # The pool itself is the user's choice; a state view inside it is not
        # survivable, so the refusal follows the packing even here.
        _install_packed_mamba_guard(kcu, orig)
        return None
    if _packed_requested():
        logger.info(
            "[kv-config] %s=1: keeping the upstream packed pool (A/B arm)",
            _ENV_PACKED,
        )
        _install_packed_mamba_guard(kcu, orig)
        return None
    if orig is None:
        # Upstream renamed or dropped the packed planner: log loudly and leave
        # the layout alone rather than guessing at a replacement seam.
        logger.warning(
            "[kv-config] vllm.v1.core.kv_cache_utils has no "
            "_get_kv_cache_config_packed; KV cache stays packed (expect "
            "pool-sized staging cost per page access on LPU)"
        )
        return False

    def _unpacked(vllm_config, kv_cache_groups, available_memory):
        return plan_unpacked(
            kcu, orig, vllm_config, kv_cache_groups, available_memory
        )

    kcu._get_kv_cache_config_packed = _unpacked
    # Separate module-level name: a call site that imported the DSV4 spelling
    # keeps the packed planner unless the alias is rebound too.
    kcu._get_kv_cache_config_deepseek_v4 = _unpacked
    setattr(kcu, _INSTALLED_ATTR, True)
    return True


__all__ = ["PATCH_NAME", "apply_kv_config_unpacked", "plan_unpacked"]
