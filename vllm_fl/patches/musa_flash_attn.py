# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MUSA FlashAttention backend selection and KV-cache routing.

Why this patch exists
---------------------
``vllm.v1.attention.backends.fa_utils`` only builds its FA entry points on CUDA.
On MUSA that branch is skipped, ``is_flash_attn_varlen_func_available()``
returns False, and selecting ``FLASH_ATTN`` fails with "FlashAttention version
not detected". The remaining backend, ``TRITON_ATTN``, degrades badly with
sequence length on S5000 (measured 13.3 s vs 1.0 s per 16k request).

Three routes are supported:

* A validated model profile can select the FlagGems-vllm attention backend
  (``AttentionFLBackend``). The profile validates the combined-view KV writer
  and the FlagTree TLE runtime before selecting it.
* A validated model profile can alternatively select the vendor ``vllm_musa``
  FLASH_ATTN backend. That backend keeps the vendor attention metadata path,
  including its GPU reductions, and its KV-cache write must be routed to the
  stride-aware FlagGems-vllm writer for combined K/V views.
* Other MUSA FLASH_ATTN requests can wire the image's ``flash_attn_interface``
  into upstream ``fa_utils`` so the regular vLLM backend works.

Timing constraint
-----------------
``vllm.v1.attention.backends.flash_attn`` imports ``flash_attn_varlen_func``
from ``fa_utils`` at module import time. The patch must be applied before that
module is imported; ``PlatformFL.get_attn_backend_cls`` is such a point because
the backend class is resolved lazily afterwards.

Scope
-----
Active only on MUSA with the vendor interface present. Other platforms and
backends are untouched. Idempotent.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_installed = False
_installed_kvcache_route: bool | None = None
_fa_utils_patch_state: list[tuple[object, str, object, object]] = []
_profile_flaggems_kvcache = False
_profile_flaggems_attention = False
_profile_vendor_attention = False


def set_profile_flaggems_kvcache(enabled: bool) -> None:
    """Select the KV-cache route from a validated model profile."""
    global _profile_flaggems_kvcache
    enabled = bool(enabled)
    if not enabled:
        _restore_vendor_musa_kvcache_patch()
    _profile_flaggems_kvcache = enabled


def _prefer_flaggems_kvcache() -> bool:
    """Opt-in: take ``reshape_and_cache_flash`` from FlagGems-vllm.

    The FlagGems-vllm entry point handles the combined K/V cache views used by
    vLLM and makes the KV-cache write a FlagGems-owned operator.
    """

    return _profile_flaggems_kvcache


def _get_flag_gems_kvcache_writer():
    """Return the FlagGems-vllm writer only when it supports combined views."""
    try:
        import importlib

        module = importlib.import_module("flaggems_vllm.ops.reshape_and_cache_flash")
    except Exception as exc:
        logger.warning(
            "The FlagGems-vllm KV-cache entry point is unavailable (%s)",
            exc,
        )
        return None
    writer = getattr(module, "reshape_and_cache_flash", None)
    if not callable(writer):
        logger.warning("The FlagGems-vllm KV-cache writer is not callable")
        return None
    if not getattr(writer, "SUPPORTS_COMBINED_VIEW_STRIDES", False):
        logger.warning(
            "The installed FlagGems-vllm KV-cache writer does not advertise "
            "combined-view stride support"
        )
        return None
    return writer


def set_profile_vendor_attention(enabled: bool) -> None:
    """Select the vendor MUSA FLASH_ATTN backend from a model profile."""
    global _profile_vendor_attention
    _profile_vendor_attention = bool(enabled)


def prefer_vendor_attention() -> bool:
    """Return whether the active model profile validated the vendor backend."""
    return _profile_vendor_attention


def set_profile_flaggems_attention(enabled: bool) -> None:
    """Select the FlagGems-vllm attention backend from a model profile."""
    global _profile_flaggems_attention
    _profile_flaggems_attention = bool(enabled)


def prefer_flaggems_attention() -> bool:
    """Return whether the active profile requires the FlagGems attention route."""
    return _profile_flaggems_attention


def validate_flaggems_attention_stack() -> None:
    """Fail closed when the FlagGems-vllm MUSA attention capability is missing.

    The Qwen3-VL profile selects FlagGems-vllm's D=128 TLE attention path and
    its stride-aware KV-cache writer.  Check the public flash-attention entry,
    the combined-view capability marker, and the FlagTree TLE primitive support
    before returning the backend class so a missing dependency cannot silently
    fall back to a different attention implementation.
    """
    try:
        import flaggems_vllm
        from flaggems_vllm.ops.reshape_and_cache_flash import (
            reshape_and_cache_flash as kv_writer,
        )
        from flaggems_vllm.runtime.backend._mthreads.ops.flash_attention.common import (
            supports_warp_tle,
        )
        from flaggems_vllm.runtime.backend._mthreads.ops.flash_attention.prefill import (
            SUPPORTS_D128_TLE_ATTENTION,
        )
    except Exception as exc:
        raise RuntimeError(
            "Qwen3-VL profile requires FlagGems-vllm MUSA TLE attention and "
            "the combined-view KV-cache writer; install the matching "
            "FlagGems-vllm build."
        ) from exc

    if not callable(getattr(flaggems_vllm, "flash_attn_varlen_func", None)):
        raise RuntimeError(
            "Qwen3-VL profile requires FlagGems-vllm flash_attn_varlen_func."
        )
    if not getattr(kv_writer, "SUPPORTS_COMBINED_VIEW_STRIDES", False):
        raise RuntimeError(
            "Qwen3-VL profile requires a FlagGems-vllm KV-cache writer with "
            "combined-view stride support."
        )
    if not SUPPORTS_D128_TLE_ATTENTION:
        raise RuntimeError(
            "Qwen3-VL profile requires FlagGems-vllm D=128 TLE attention support."
        )
    if not supports_warp_tle():
        raise RuntimeError(
            "Qwen3-VL profile requires the FlagTree 3.6 MUSA TLE runtime "
            "(triton.experimental.tle warp-specialization primitives)."
        )


_PATCHED_NAMES = (
    "flash_attn_varlen_func",
    "get_scheduler_metadata",
    "reshape_and_cache_flash",
    "compile_flash_attn_varlen_func_from_specs",
    "is_flash_attn_varlen_func_available",
    "get_flash_attn_version",
    "is_fa_version_supported",
    "flash_attn_supports_sinks",
    "flash_attn_supports_mla",
)
_ABSENT = object()


def _musa_fa2_available() -> bool:
    try:
        import flash_attn_interface
    except ImportError:
        return False
    # Importing the module alone does not prove the capability; require the
    # callables this patch binds, and the MUSA device itself.
    for name in ("flash_attn_varlen_func", "get_scheduler_metadata"):
        if not callable(getattr(flash_attn_interface, name, None)):
            return False
    try:
        import torch
        import torch_musa  # noqa: F401

        return torch.musa.is_available()
    except Exception:
        return False


def apply_musa_flash_attn_patch() -> bool:
    """Install the MUSA FA2 bindings in ``vllm...fa_utils``. Idempotent."""
    global _fa_utils_patch_state, _installed, _installed_kvcache_route
    desired_kvcache_route = _prefer_flaggems_kvcache()
    if _installed and _installed_kvcache_route == desired_kvcache_route:
        return True
    previous_state = list(_fa_utils_patch_state) if _installed else []
    if not _musa_fa2_available():
        if desired_kvcache_route:
            raise RuntimeError(
                "Qwen3-VL profile requires the MUSA FA2 interface and the "
                "stride-aware FlagGems-vllm KV-cache writer."
            )
        return False

    try:
        # Resolve through sys.modules so a caller that replaces the module
        # (tests, or a vendor fork) patches the object it actually controls;
        # ``import ... as`` would return the parent package attribute and skip
        # the replacement.
        import importlib
        import sys

        from flash_attn_interface import (
            flash_attn_varlen_func as _vendor_varlen,
            get_scheduler_metadata as _vendor_scheduler_metadata,
        )

        from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
            triton_reshape_and_cache_flash,
        )
    except ImportError as exc:
        logger.debug("MUSA FlashAttention patch is unavailable: %s", exc)
        return False

    fa_utils = sys.modules.get("vllm.v1.attention.backends.fa_utils")
    if fa_utils is None:
        fa_utils = importlib.import_module("vllm.v1.attention.backends.fa_utils")

    def make_varlen_wrapper(target):
        def flash_attn_varlen_func(*args, **kwargs):
            # The vendor/FlagGems FA2 interface does not accept vLLM's newer
            # ALiBi keyword. Models that pass a real mask must fail loudly
            # instead of silently dropping it.
            alibi = kwargs.pop("alibi_slopes", None)
            if alibi is not None:
                raise ValueError("MUSA FA2 does not support alibi_slopes.")
            fa_version = kwargs.pop("fa_version", None)
            if fa_version is not None and int(fa_version) != 2:
                raise ValueError(
                    f"MUSA FA2 only supports fa_version=2, got {fa_version}."
                )
            for name in ("dynamic_causal", "mask_mod", "aux_tensors"):
                value = kwargs.pop(name, None)
                if value is not None:
                    raise NotImplementedError(f"MUSA FA2 does not support {name}.")
            return target(*args, **kwargs)

        return flash_attn_varlen_func

    flash_attn_varlen_func = make_varlen_wrapper(_vendor_varlen)

    # The vendor interface is FA2-only. Every version probe must report 2 so
    # the FLASH_ATTN backend does not take the FA3/FA4 capability path (MUSA
    # capability numbers are not NVIDIA SM values and would mis-dispatch).
    def get_flash_attn_version(*args, **kwargs):
        return 2

    def is_fa_version_supported(fa_version: int) -> bool:
        return int(fa_version) == 2

    replacements = {
        "flash_attn_varlen_func": flash_attn_varlen_func,
        "get_scheduler_metadata": _vendor_scheduler_metadata,
        # No _C_cache_ops.reshape_and_cache_flash on MUSA; the Triton
        # implementation is the portable fallback already used by TRITON_ATTN.
        "reshape_and_cache_flash": triton_reshape_and_cache_flash,
        "compile_flash_attn_varlen_func_from_specs": None,
        "is_flash_attn_varlen_func_available": lambda: True,
        "get_flash_attn_version": get_flash_attn_version,
        "is_fa_version_supported": is_fa_version_supported,
        # These feature probes gate optional arguments the vendor API lacks.
        "flash_attn_supports_sinks": lambda: False,
        "flash_attn_supports_mla": lambda: False,
    }

    if desired_kvcache_route:
        writer = _get_flag_gems_kvcache_writer()
        if writer is None:
            raise RuntimeError(
                "Qwen3-VL profile requires the stride-aware FlagGems-vllm "
                "KV-cache writer; install a FlagGems-vllm build that "
                "provides combined-view support."
            )
        replacements["reshape_and_cache_flash"] = writer
        logger.info("Routing reshape_and_cache through FlagGems-vllm")
    previous_objects = {
        name: getattr(fa_utils, name, _ABSENT) for name in _PATCHED_NAMES
    }
    originals = dict(previous_objects)
    if previous_state:
        for module, name, original, _patched in previous_state:
            if module is fa_utils:
                originals[name] = original
    applied = []
    try:
        for name, replacement in replacements.items():
            setattr(fa_utils, name, replacement)
            applied.append(name)
    except Exception:
        for name in reversed(applied):
            original = previous_objects[name]
            if original is _ABSENT:
                if hasattr(fa_utils, name):
                    delattr(fa_utils, name)
            else:
                setattr(fa_utils, name, original)
        raise
    _fa_utils_patch_state = [
        (fa_utils, name, originals[name], replacements[name]) for name in applied
    ]
    _installed_kvcache_route = desired_kvcache_route
    _installed = True
    logger.info("MUSA FlashAttention v2 bindings installed in fa_utils")
    return True


def unapply_musa_flash_attn_patch() -> bool:
    """Restore the upstream ``fa_utils`` bindings owned by this patch."""
    global _fa_utils_patch_state, _installed, _installed_kvcache_route
    originals = _fa_utils_patch_state
    _fa_utils_patch_state = []
    _installed_kvcache_route = None
    _installed = False
    if not originals:
        return False

    restored = False
    for module, name, original, patched in reversed(originals):
        if getattr(module, name, _ABSENT) is not patched:
            logger.warning(
                "Skipping restore of externally replaced %s.%s binding",
                getattr(module, "__name__", module),
                name,
            )
            continue
        if original is _ABSENT:
            try:
                delattr(module, name)
            except AttributeError:
                pass
        else:
            setattr(module, name, original)
        restored = True
    if restored:
        logger.info("Restored upstream MUSA fa_utils bindings")
    return restored


_vendor_kvcache_installed = False
_vendor_kvcache_originals: list[tuple[object, str, object, object]] = []


def apply_vendor_musa_kvcache_patch() -> bool:
    """Route the vendor MUSA FLASH_ATTN KV write through FlagGems-vllm.

    ``vllm_musa`` imports ``reshape_and_cache_flash`` from its attention
    ``fa_utils`` module and binds it again in the backend module. Both bindings
    must point at the stride-aware FlagGems-vllm writer for combined K/V views.
    Validation happens before any mutation, and a partial assignment is rolled
    back atomically.
    """

    global _vendor_kvcache_installed, _vendor_kvcache_originals
    if not _prefer_flaggems_kvcache():
        return False
    if _vendor_kvcache_installed:
        return True

    gems_reshape_and_cache = _get_flag_gems_kvcache_writer()
    if gems_reshape_and_cache is None:
        return False
    try:
        import importlib

        fa_utils = importlib.import_module("vllm_musa.v1.attention.backends.fa_utils")
        flash_attn = importlib.import_module(
            "vllm_musa.v1.attention.backends.flash_attn"
        )
    except Exception as exc:
        logger.warning(
            "The vllm_musa KV-cache modules are unavailable (%s); "
            "keeping the vendor binding",
            exc,
        )
        return False

    original_fa_utils = getattr(fa_utils, "reshape_and_cache_flash", None)
    original_flash_attn = getattr(flash_attn, "reshape_and_cache_flash", None)
    if not callable(original_fa_utils) or not callable(original_flash_attn):
        logger.warning(
            "vllm_musa does not expose reshape_and_cache_flash on both its "
            "fa_utils and FLASH_ATTN modules; keeping the vendor binding."
        )
        return False

    applied: list[tuple[object, str, object, object]] = []
    try:
        for module, name in (
            (fa_utils, "reshape_and_cache_flash"),
            (flash_attn, "reshape_and_cache_flash"),
        ):
            original = getattr(module, name)
            setattr(module, name, gems_reshape_and_cache)
            applied.append((module, name, original, gems_reshape_and_cache))
    except Exception:
        for module, name, original, _ in reversed(applied):
            try:
                setattr(module, name, original)
            except Exception:
                logger.exception(
                    "Failed to roll back vllm_musa KV-cache binding %s", name
                )
        logger.exception(
            "Failed to route vllm_musa reshape_and_cache_flash through FlagGems-vllm"
        )
        return False

    _vendor_kvcache_originals = applied
    _vendor_kvcache_installed = True
    logger.info("Routing vllm_musa reshape_and_cache_flash through FlagGems-vllm")
    return True


def _restore_vendor_musa_kvcache_patch() -> None:
    """Undo the profile-owned vllm_musa binding before disabling the route."""
    global _vendor_kvcache_installed, _vendor_kvcache_originals
    originals = _vendor_kvcache_originals
    if not originals:
        _vendor_kvcache_installed = False
        return
    for index in range(len(originals) - 1, -1, -1):
        module, name, original, patched = originals[index]
        if getattr(module, name, None) is not patched:
            logger.warning(
                "Skipping restore of externally replaced %s.%s binding",
                getattr(module, "__name__", module),
                name,
            )
            continue
        setattr(module, name, original)
    _vendor_kvcache_originals = []
    _vendor_kvcache_installed = False
    logger.info("Restored the vendor vllm_musa reshape_and_cache_flash binding")
