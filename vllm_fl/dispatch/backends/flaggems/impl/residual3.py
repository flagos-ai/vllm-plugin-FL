# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve the optional FlagGems public entry before the first launch."""

import inspect

from vllm_fl.dispatch.types import BackendImplKind, BackendPriority, OpImpl


def available():
    import flag_gems
    import torch

    fn = getattr(flag_gems, "residual3_rms_norm", None)
    if getattr(flag_gems, "vendor_name", None) != "metax" or not callable(fn):
        return False
    if not torch.cuda.is_available():
        return False
    if "c550" not in torch.cuda.get_device_name().lower():
        return False
    inspect.signature(fn).bind(*([None] * 6), epsilon=1.0e-6)
    return True


def residual3_rms_norm(a, b, c, w, p, y, epsilon=1.0e-6):
    import flag_gems

    return flag_gems.residual3_rms_norm(a, b, c, w, p, y, epsilon=epsilon)


residual3_rms_norm._is_available = available


def register_residual3(registry, allow):
    if allow("residual3_rms_norm"):
        registry.register_impl(
            OpImpl(
                op_name="residual3_rms_norm",
                impl_id="default.flagos",
                kind=BackendImplKind.DEFAULT,
                vendor=None,
                priority=BackendPriority.DEFAULT,
                fn=residual3_rms_norm,
            )
        )
