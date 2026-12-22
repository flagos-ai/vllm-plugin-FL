# Copyright (c) 2026 BAAI. All rights reserved.

"""
Reference operator implementations using PyTorch.
"""

from .activation import silu_and_mul_torch, gelu_and_mul_torch
from .embedding import embedding_torch
from .normalization import rms_norm_torch
from .rotary import rotary_embedding_torch

__all__ = [
    "silu_and_mul_torch",
    "gelu_and_mul_torch",
    "embedding_torch",
    "rms_norm_torch",
    "rotary_embedding_torch",
]
