# Copyright (c) 2026 BAAI. All rights reserved.

"""MUSA activation operator implementations."""

from __future__ import annotations

import torch


def silu_and_mul_musa(obj, x: torch.Tensor) -> torch.Tensor:
    """SiLU activation followed by element-wise multiplication.

    ``aten::swish_glu`` is the fused MUSA device implementation.  Its input
    contract is checked before launch because the kernel aborts on an odd
    split dimension.  Unsupported inputs raise rather than being recomputed
    by a PyTorch reference path in the vendor backend.
    """
    fused = getattr(torch.ops.aten, "swish_glu", None)
    if fused is None:
        raise RuntimeError("MUSA fused SwiGLU kernel is unavailable")
    if x.dim() < 1 or x.shape[-1] % 2 != 0:
        raise ValueError("MUSA fused SwiGLU requires an even last dimension")
    return fused(x)
