# Copyright (c) 2026 BAAI. All rights reserved.

"""MUSA normalization operator implementations.

This backend exposes the MUSA device kernel directly.  Unsupported contracts
are rejected before execution so the dispatcher can choose another backend;
the vendor backend does not contain a PyTorch reference implementation.
"""

from __future__ import annotations

from typing import Optional, Union

import torch


def _fused_rms_norm_available() -> bool:
    return hasattr(torch.ops.aten, "_fused_rms_norm")


def rms_norm_musa(
    obj,
    x: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """RMS normalization using the MUSA fused kernel.

    ``aten::_fused_rms_norm`` returns ``(output, rstd)``.  It has no
    ``variance_size_override`` mode and no add-and-normalize overload.  The
    residual path therefore performs a device add followed by the vendor
    RMSNorm kernel; all other unsupported contracts fail before execution.
    """
    # ``RMSNorm(has_weight=False)`` still allocates a placeholder weight but
    # sets pass_weight/pass_weight_add=False.  Do not apply that placeholder.
    pass_weight = getattr(
        obj,
        "pass_weight_add" if residual is not None else "pass_weight",
        True,
    )
    weight = obj.weight if pass_weight else None
    epsilon = obj.variance_epsilon
    hidden = getattr(obj, "hidden_size", None)
    if hidden is None and weight is not None:
        hidden = weight.shape[0]
    variance_override = getattr(obj, "variance_size_override", None)

    if not _fused_rms_norm_available():
        raise RuntimeError("MUSA fused RMSNorm kernel is unavailable")
    if variance_override is not None:
        raise NotImplementedError(
            "MUSA fused RMSNorm does not support variance_size_override"
        )
    if hidden is None or x.dim() < 1 or x.shape[-1] != hidden:
        raise ValueError(
            "MUSA fused RMSNorm requires the last dimension to equal hidden_size"
        )
    if weight is not None and (
        weight.dim() != 1
        or weight.shape[0] != hidden
        or weight.dtype != x.dtype
        or weight.device != x.device
    ):
        raise ValueError("MUSA fused RMSNorm received an incompatible weight")

    if residual is None:
        out, _rstd = torch.ops.aten._fused_rms_norm(x, [hidden], weight, epsilon)
        return out

    # No fused add-and-normalize kernel exists in this build.  This is the
    # vendor residual path: one device add followed by the vendor RMSNorm.
    summed = x + residual
    out, _rstd = torch.ops.aten._fused_rms_norm(summed, [hidden], weight, epsilon)
    return out, summed
