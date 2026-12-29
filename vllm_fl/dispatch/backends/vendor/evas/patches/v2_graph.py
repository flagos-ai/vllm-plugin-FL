# Copyright (c) 2026 BAAI. All rights reserved.
"""Route vLLM V2 ``ModelCudaGraphManager`` to segmented LPUGraph on LPU."""

from __future__ import annotations

import logging

from ._patch_utils import rebind, record_binding

logger = logging.getLogger(__name__)

_PATCHED = False


def patch_v2_graph() -> None:
    """Install ``EvasModelGraphManager`` for V2 FULL decode LPUGraph capture."""
    if _PATCHED:
        return
    from vllm.v1.worker.gpu import cudagraph_utils

    from ..graph import get_evas_model_graph_manager_cls

    evas_cls = get_evas_model_graph_manager_cls()
    original = cudagraph_utils.ModelCudaGraphManager
    if original is evas_cls:
        globals()["_PATCHED"] = True
        return
    record_binding(cudagraph_utils, "ModelCudaGraphManager")
    cudagraph_utils.ModelCudaGraphManager = evas_cls
    rebind({"ModelCudaGraphManager": (original, evas_cls)})
    globals()["_PATCHED"] = True
    logger.info("EVAS V2 segmented LPUGraph manager installed")
