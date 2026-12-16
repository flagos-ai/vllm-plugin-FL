# Copyright (c) 2026 BAAI. All rights reserved.

"""Force vLLM's explicit-copy buffer path on gcu300.

vLLM 0.32 infers UVA support from pinned memory alone
(``vllm.utils.platform_utils.is_uva_available``), but ``UvaBuffer`` also needs
``torch.ops._C.get_cuda_view_from_cpu_tensor``, which only CUDA/XPU builds
provide.  gcu300 can allocate pinned memory but has no device mapping for it,
so ``UvaBuffer`` construction aborts Model Runner V2:

    RuntimeError: vLLM empty builds do not provide a mapped CUDA view ...

Reporting UVA as unavailable makes ``StagedWriteTensor``/``UvaBufferPool`` take
upstream's ``NonUvaBuffer`` (explicit copy) path.  Scoped to gcu300 (S60);
gcu400/L600 keeps upstream UVA support.
"""

from __future__ import annotations

import sys

from vllm.logger import init_logger

logger = init_logger(__name__)

_PATCH_FLAG = "_fl_gcu_uva_patched"


def _uva_unavailable() -> bool:
    return False


def apply_uva_unavailable_gcu_patch() -> bool:
    """Report UVA as unavailable on gcu300 (idempotent)."""
    from .device_arch import is_gcu300

    if not is_gcu300():
        return False
    import vllm.utils.platform_utils as platform_utils

    if getattr(platform_utils, _PATCH_FLAG, False):
        return False
    setattr(platform_utils, _PATCH_FLAG, True)
    platform_utils.is_uva_available = _uva_unavailable

    # ``from ... import is_uva_available`` copies the callable; rebind it in
    # every vLLM module that already imported it.
    for name, module in list(sys.modules.items()):
        if name.startswith("vllm.") and module is not platform_utils:
            if getattr(module, "is_uva_available", None) is not None:
                module.is_uva_available = _uva_unavailable

    logger.info(
        "gcu300: reported UVA as unavailable (no get_cuda_view_from_cpu_tensor); "
        "Model Runner uses the explicit-copy buffer fallback"
    )
    return True
