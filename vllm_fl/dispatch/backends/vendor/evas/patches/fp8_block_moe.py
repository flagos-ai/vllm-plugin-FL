# Copyright (c) 2026 BAAI. All rights reserved.
"""Install the Evas FP8 block MoE selector on the LPU platform.

The selector binds vLLM 0.32's block-scaled FP8 MoE policy (both the oracle
module and the quant module copy) to the Evas experts adapter. It used to be
installed from the generic ``add_oot_quant_kernel()``, which runs on every OOT
platform; it now follows the Evas patch pipeline, so non-LPU platforms never
rebind the upstream selector. The selector keeps its own LPU + whitelist gate
and delegates to the upstream policy otherwise.
"""

from __future__ import annotations

from vllm.logger import init_logger

logger = init_logger(__name__)


def patch_fp8_block_moe_selector() -> bool:
    """Install the Evas block FP8 MoE selector (idempotent)."""
    from vllm_fl.dispatch.backends.vendor.evas.impl.moe.moe import (
        install_evas_fp8_block_moe_selector,
    )

    installed = install_evas_fp8_block_moe_selector()
    logger.info("Evas FP8 block MoE selector installed (rebound=%s)", installed)
    return installed
