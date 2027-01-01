# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Input and dispatcher contract used by the isolated and integrated C550 bmm."""

import torch

BMM = torch.ops.aten.bmm.default
SELECT = torch._C.DispatchKey.BackendSelect


def _fits_offsets(tensor):
    # FG calculates pointer displacements from tensor.data_ptr() using int32 indices.
    return (
        sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
        < 2**31
    )


def _eligible(a, b):
    return (
        a.is_cuda
        and a.device == b.device
        and a.dtype == b.dtype == torch.bfloat16
        and a.layout == b.layout == torch.strided
        and a.ndim == b.ndim == 3
        and a.size(0) == b.size(0)
        and a.size(2) == b.size(1)
        and a.numel() > 0
        and b.numel() > 0
        and _fits_offsets(a)
        and _fits_offsets(b)
        and a.size(0) * a.size(1) * b.size(2) < 2**31
        and not a.is_neg()
        and not b.is_neg()
        and not a._is_zerotensor()
        and not b._is_zerotensor()
    )
