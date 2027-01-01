# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Optional DiT optimizations that keep the original FP16 autocast boundary."""

from contextvars import ContextVar
from functools import wraps

import torch
import torch.nn.functional as F

from .audio import require


def autocast_half():
    return (
        torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.float16
    )


def frozen_linear(module):
    require(
        type(module) is torch.nn.Linear
        and not module.training
        and module.weight.is_cuda,
        "Expected frozen CUDA linear",
    )
    weight = module.weight.detach().to(torch.float16)
    bias = module.bias.detach().to(torch.float16) if module.bias is not None else None

    def compute(x):
        require(
            autocast_half() and x.dtype in (torch.float16, torch.float32),
            "Unexpected projection dtype",
        )
        return F.linear(x, weight, bias)

    return compute, weight.numel() * 2 + (bias.numel() * 2 if bias is not None else 0)


class SharedTimeEmbedding:
    """Use the same SiLU(t) only when t is the very same tensor in one DiT call."""

    def __init__(self):
        self.slot = ContextVar("cv3_silu_time", default=None)

    def wrapper(self, orig):
        @wraps(orig)
        def forward(*a, **kw):
            stamp = self.slot.set([None, None])
            try:
                return orig(*a, **kw)
            finally:
                self.slot.reset(stamp)

        return forward

    def silu(self, x):
        record = self.slot.get()
        if record is None:
            return F.silu(x)
        if x is not record[0]:
            record[0] = x
            record[1] = F.silu(x)
        return record[1]
