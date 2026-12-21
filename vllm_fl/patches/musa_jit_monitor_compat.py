# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tolerate the Triton 3.2 knobs API used by the MUSA native image."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_patched = False


def patch_jit_monitor_for_legacy_triton() -> bool:
    """Keep vLLM's JIT monitor away from an unavailable Triton hook.

    vLLM 0.28 assumes ``triton.knobs.runtime`` exists.  The official MUSA
    vLLM 0.28 image ships Triton 3.2, whose knobs module predates that
    namespace.  The monitor's other hooks (CuTeDSL and TileLang) remain
    active; only the unsupported Triton post-compile hook is skipped.
    """
    global _patched
    if _patched:
        return True
    try:
        from triton import knobs
        from vllm.utils import jit_monitor
    except ImportError:
        return False
    if hasattr(knobs, "runtime"):
        _patched = True
        return True
    original = jit_monitor._setup_triton_jit_hook
    if getattr(original, "_vllm_fl_legacy_triton", False):
        _patched = True
        return True

    def _setup_triton_jit_hook_without_runtime() -> None:
        logger.warning(
            "Triton %s does not expose knobs.runtime; skipping the "
            "unsupported Triton JIT-compilation monitor hook",
            getattr(__import__("triton"), "__version__", "unknown"),
        )

    _setup_triton_jit_hook_without_runtime._vllm_fl_legacy_triton = True
    jit_monitor._setup_triton_jit_hook = _setup_triton_jit_hook_without_runtime
    _patched = True
    return True
