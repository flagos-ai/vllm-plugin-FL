# Copyright (c) 2026 BAAI. All rights reserved.

"""RMS normalization from the installed vendor library."""

import torch


def rms_norm_hygon(obj, x, residual=None):
    import aiter

    if residual is not None:
        aiter.fused_add_rms_norm_cu(x, residual, obj.weight, obj.variance_epsilon)
        return x, residual
    out = torch.empty_like(x)
    aiter.rms_norm_cu(out, x, obj.weight, obj.variance_epsilon)
    return out
