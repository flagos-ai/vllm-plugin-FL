# Copyright (c) 2026 BAAI. All rights reserved.

"""Meta (fake) kernels for the fused MUSA operators used by this backend.

The MUSA build ships ``aten::_fused_rms_norm``, ``aten::swish_glu`` and
``aten::_fused_swiglu_forward`` without meta kernels. vLLM serves with
``torch.compile``, and Dynamo refuses to trace an operator that cannot run on
fake tensors:

    torch._dynamo.exc.Unsupported: Operator does not support running with
    fake tensors -- unsupported operator: aten._fused_swiglu_forward.default

Registering shape-only meta kernels lets Dynamo trace through the call while
the real kernel still executes at runtime.

Shapes are fixed by the ATen schemas and were verified against real MUSA
execution:
  swish_glu / _fused_swiglu_forward : [..., 2d] -> [..., d], same dtype
  _fused_rms_norm                   : [..., H] -> (out[..., H] same dtype,
                                        rstd[...] float32)
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_registered = False


def _swish_glu_fake(x):
    return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))


def _fused_rms_norm_fake(x, normalized_shape, weight=None, eps=None):
    import torch

    out = x.new_empty(x.shape)
    rstd = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
    return out, rstd


def register_fused_kernel_meta() -> bool:
    """Register meta kernels for the fused MUSA ops. Idempotent.

    Returns True when at least one kernel was registered by this call.
    """
    global _registered
    if _registered:
        return False
    try:
        from torch.library import register_fake
    except ImportError:
        logger.debug("register_fake is unavailable; fused ops stay eager-only")
        return False

    registered = 0
    for name, fn in (
        ("aten::swish_glu", _swish_glu_fake),
        ("aten::_fused_swiglu_forward", _swish_glu_fake),
        ("aten::_fused_rms_norm", _fused_rms_norm_fake),
    ):
        try:
            register_fake(name, fn)
            registered += 1
        except Exception as exc:  # already registered or op absent
            logger.debug("Meta kernel for %s not registered: %s", name, exc)

    _registered = True
    return registered > 0
