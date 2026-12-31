# Copyright (c) 2026 BAAI. All rights reserved.

"""
Reference normalization operator implementations using PyTorch.
"""

from __future__ import annotations

import torch


def rms_norm_torch(
    obj,
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    RMS normalization using PyTorch.

    Args:
        x: Input tensor
        residual: Optional residual tensor
        obj: The calling obj (e.g., RMSNorm layer)

    Returns:
        Normalized tensor, or tuple of (normalized, residual) if residual is provided
    """
    # Get weight and epsilon from obj
    weight = obj.weight
    epsilon = obj.variance_epsilon

    input_dtype = x.dtype
    x = x.float()
    if residual is not None:
        x = x + residual.float()
        residual = x.to(input_dtype)

    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + epsilon)
    output = (weight.float() * x).to(input_dtype)

    if residual is not None:
        return output, residual
    return output
