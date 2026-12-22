# Copyright (c) 2026 BAAI. All rights reserved.
"""FlagGems embedding operator implementation."""

from __future__ import annotations

import torch
from vllm.platforms import current_platform


def embedding_flaggems(obj, indices: torch.Tensor) -> torch.Tensor:
    """Embed ``indices`` into ``obj.weight`` using FlagGems.

    Under MUSA graph capture, use the opaque ``vllm_fl_musa.embedding`` custom
    op so Dynamo records a stable boundary and the kernel is captured in the
    graph.  Eager and other-platform calls use FlagGems directly.
    """
    weight = obj.weight
    if (
        current_platform.device_type == "musa"
        and weight.device.type == "musa"
        and torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
    ):
        from .musa_ops import embedding as musa_embedding

        return musa_embedding(weight, indices)

    from flag_gems.ops.embedding import embedding as gems_embedding

    return gems_embedding(weight, indices)


__all__ = ["embedding_flaggems"]
