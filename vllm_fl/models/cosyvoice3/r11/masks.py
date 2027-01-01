# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Re-use the non-streaming Flow attention mask only within one DiT.forward invocation."""

from contextvars import ContextVar
from functools import wraps

import torch
from torch.nn import functional as F


class AttentionMask:
    def __init__(self):
        self.mask = None
        self.additive = None
        self.built = 0

    def convert(self, mask, dtype):
        if not (torch.is_tensor(mask) and mask.ndim == 4 and mask.dtype == torch.bool):
            return mask
        if self.mask is not mask or self.additive.dtype != dtype:
            inverted = torch.logical_not(mask)
            value = torch.zeros(mask.shape, device=mask.device, dtype=dtype)
            value.masked_fill_(inverted, float("-inf"))
            self.mask = mask
            self.additive = value
            self.built += 1
        return self.additive


class ScopedSDPA:
    def __init__(self):
        self.cache = ContextVar("cv3_forward_attention_mask", default=None)

    def __getattr__(self, name):
        return getattr(F, name)

    def scaled_dot_product_attention(self, q, k, v, *, attn_mask=None, **kwargs):
        context = self.cache.get()
        if context is not None:
            attn_mask = context.convert(attn_mask, q.dtype)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, **kwargs)

    def bind(self, original):
        @wraps(original)
        def scoped(*args, **kwargs):
            token = self.cache.set(AttentionMask())
            try:
                return original(*args, **kwargs)
            finally:
                self.cache.reset(token)

        return scoped


_slot = ContextVar("cv3_output_mask", default=None)


def scoped(fn):
    @wraps(fn)
    def forward(*args, **kwargs):
        stamp = _slot.set([None, None])
        try:
            return fn(*args, **kwargs)
        finally:
            _slot.reset(stamp)

    return forward


def apply(y, mask):
    record = _slot.get()
    if record is None:
        return y.masked_fill(~mask[:, 0, -1].unsqueeze(-1), 0.0)
    if mask is not record[0]:
        if mask.ndim != 4 or mask.dtype != torch.bool or mask.shape[-1] != y.size(1):
            raise ValueError("Expected a non-streaming DiT attention mask")
        record[1] = ~mask[:, 0, -1].unsqueeze(-1)
        record[0] = mask
    # y is the fresh output of to_out[0], followed by a dropout in eval mode.
    if torch.is_grad_enabled() or y.requires_grad:
        raise RuntimeError("An inference-only output buffer is required")
    return y.masked_fill_(record[1], 0.0)
