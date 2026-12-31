# Copyright (c) 2026 BAAI. All rights reserved.

"""Activation operators from the installed vendor library."""

import torch


def silu_and_mul_hygon(obj, x):
    import aiter

    out = torch.empty_like(x[..., : x.shape[-1] // 2])
    aiter.silu_and_mul(out, x)
    return out


def gelu_and_mul_hygon(obj, x):
    import aiter

    out = torch.empty_like(x[..., : x.shape[-1] // 2])
    approximate = getattr(obj, "approximate", "none")
    kernel = aiter.gelu_tanh_and_mul if approximate == "tanh" else aiter.gelu_and_mul
    kernel(out, x)
    return out
