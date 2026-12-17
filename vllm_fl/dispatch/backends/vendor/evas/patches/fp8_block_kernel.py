# Copyright (c) 2026 BAAI. All rights reserved.
"""Register the evas block-scaled FP8 kernel by writing vLLM's table directly.

``register_linear_kernel`` has no block-FP8 type, and the generic OOT path
would otherwise clone the unusable CUDA candidates into this table.
"""

from __future__ import annotations

from ._patch_utils import record_mapping_entry

_PATCHED = False


def patch_fp8_block_kernel() -> None:
    """Install the evas kernel as the LPU candidate list (idempotent)."""
    global _PATCHED
    if _PATCHED:
        return
    from vllm.model_executor.kernels import linear as linear_kernels
    from vllm.platforms import PlatformEnum

    from ..impl.fp8_block_linear import EvasFp8BlockScaledMMLinearKernel

    # ``add_oot_quant_kernel`` clones a native platform's list into OOT only
    # when the key is absent, so writing the key here also keeps the CUDA
    # candidates out of this table on LPU. Other OOT vendors share the plugin
    # but not this patch: it runs only for device_type == "lpu".
    candidates = linear_kernels._POSSIBLE_FP8_BLOCK_KERNELS
    record_mapping_entry(candidates, PlatformEnum.OOT)
    candidates[PlatformEnum.OOT] = [EvasFp8BlockScaledMMLinearKernel]
    _PATCHED = True
