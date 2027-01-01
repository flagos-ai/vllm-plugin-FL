# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Pack the three DiT input projections. Only the non-streaming FP16 inference path is used."""

import torch
import torch.nn.functional as F

from . import masks, rotary
from .audio import require


def pack(attn):
    projections = (attn.to_q, attn.to_k, attn.to_v)
    require(
        all(
            type(p) is torch.nn.Linear and p.bias is not None and not p.training
            for p in projections
        ),
        "Need three frozen biased DiT projections",
    )
    with torch.no_grad():
        w = torch.cat([p.weight.detach().half() for p in projections], dim=0)
        b = torch.cat([p.bias.detach().half() for p in projections])
    return w, b


def project(x, weights):
    require(
        torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.float16,
        "Need FP16 autocast for DiT",
    )
    return F.linear(x, *weights).chunk(3, dim=-1)


class PackedAttention:
    """Read one QKV projection per DiT block. The mask belongs to one forward."""

    def __init__(self, attn, sdpa):
        self.weights = pack(attn)
        self.sdpa = sdpa

    def __call__(self, attn, x, mask=None, rope=None):
        q, k, v = project(x, self.weights)
        if rope is not None:
            q, k = rotary.apply(q, k, *rope)
        heads = attn.heads
        b, t, w = q.shape

        def split(z):
            return z.view(b, t, heads, w // heads).transpose(1, 2)

        require(mask is not None and mask.ndim == 4, "Expected non-streaming DiT mask")
        y = self.sdpa(
            split(q), split(k), split(v), attn_mask=mask, dropout_p=0.0, is_causal=False
        )
        y = y.transpose(1, 2).reshape(b, t, w).to(q.dtype)
        y = attn.to_out[1](attn.to_out[0](y))
        return masks.apply(y, mask)
