# Copyright (c) 2026 BAAI. All rights reserved.
"""Reference embedding operator implementation using PyTorch."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def embedding_torch(obj, indices: torch.Tensor) -> torch.Tensor:
    """Reference implementation: mirror vLLM's F.embedding path."""
    return F.embedding(indices.long(), obj.weight)


__all__ = ["embedding_torch"]
