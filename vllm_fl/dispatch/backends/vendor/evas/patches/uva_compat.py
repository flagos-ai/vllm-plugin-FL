# Copyright (c) 2026 BAAI. All rights reserved.
"""Report UVA as unavailable on LPU so V2 uses ``NonUvaBuffer``.

LPU has pinned memory but no host-to-device mapping, so the UVA path dies in
``get_accelerator_view_from_cpu_tensor``. ``is_pin_memory_available`` stays
untouched so pinned staging and async H2D keep working.
"""

from __future__ import annotations

import sys

from vllm.logger import init_logger

logger = init_logger(__name__)

_PATCH_FLAG = "_fl_lpu_uva_patched"


def _uva_unavailable() -> bool:
    return False


def apply_uva_compat() -> bool:
    """Report UVA as unavailable on LPU (idempotent)."""
    from vllm.utils import platform_utils

    if getattr(platform_utils, _PATCH_FLAG, False):
        return False
    setattr(platform_utils, _PATCH_FLAG, True)

    original = platform_utils.is_uva_available
    # Drop any memoized True from an earlier probe before rebinding.
    cache_clear = getattr(original, "cache_clear", None)
    if cache_clear is not None:
        cache_clear()
    platform_utils.is_uva_available = _uva_unavailable

    # ``from ... import is_uva_available`` copies the callable; rebind it in
    # every vLLM module that already imported it.
    for name, module in list(sys.modules.items()):
        if name.startswith("vllm.") and module is not platform_utils:
            if getattr(module, "is_uva_available", None) is not None:
                module.is_uva_available = _uva_unavailable

    logger.info(
        "LPU: reported UVA as unavailable (pinned memory exists but has no "
        "host-to-device mapping); V2 model runner uses NonUvaBuffer explicit "
        "copies"
    )
    return True
