# Copyright (c) 2026 BAAI. All rights reserved.
"""Shared dense-tensor normalization for EVAS Triton kernel launches.

EVAS Triton kernels address buffers through ``buffer_bridge`` and require a
dense, zero-storage-offset base.  On LPU a view over a larger backing storage
may also report ``split_dim != -1`` while its logical view is smaller than its
backing storage; cloning materializes a dense base without changing values.
"""

from __future__ import annotations

import torch


def dense_lpu_tensor(tensor: torch.Tensor | None) -> torch.Tensor | None:
    """Return a dense zero-offset tensor safe for EVAS Triton buffer_bridge."""
    if tensor is None:
        return None
    if not tensor.is_contiguous() or tensor.storage_offset() != 0:
        return tensor.clone(memory_format=torch.contiguous_format)
    if (
        tensor.device.type == "lpu"
        and tensor.numel() > 0
        and getattr(tensor, "split_dim", lambda: -1)() != -1
        and tensor.untyped_storage().size() // tensor.element_size() != tensor.numel()
    ):
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor
