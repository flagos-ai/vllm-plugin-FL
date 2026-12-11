# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Complete the optional RMSNorm on vLLM 0.32's native mHC paths."""

import inspect
from contextlib import ExitStack

import torch

from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_torch
from vllm.model_executor.layers.mhc import (
    MHCFusedPostPreOp,
    MHCPreOp,
    _apply_mhc_norm,
)



class MacaMHCPreOp(MHCPreOp):
    def forward_oot(
        self,
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        n_splits=1,
        norm_weight=None,
        norm_eps=0.0,
    ):
        def pre(rows):
            post, comb, layer_input = mhc_pre_torch(
                rows, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
                hc_post_mult_value, sinkhorn_repeat, n_splits,
            )
            return post, comb, _apply_mhc_norm(layer_input, norm_weight, norm_eps)

        # Preserve the one-row FP32 reduction order on small verify batches.
        # A one-ULP change here can select a different downstream INT8 expert.
        if residual.ndim == 3 and residual.shape[1] == 4 and 1 < residual.shape[0] <= 4:
            results = [pre(row) for row in residual.split(1)]
            return tuple(torch.cat(part, dim=0) for part in zip(*results))
        return pre(residual)


class MacaMHCFusedPostPreOp(MHCFusedPostPreOp):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pre = MHCPreOp()

    def forward_oot(
        self,
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        n_splits=1,
        tile_n=1,
        norm_weight=None,
        norm_eps=0.0,
    ):
        state = mhc_post_torch(x, residual, post_layer_mix, comb_res_mix)
        post, comb, layer_input = self.pre(
            state,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            n_splits,
            norm_weight,
            norm_eps,
        )
        return state, post, comb, layer_input


def _register_mhc():
    pairs = ((MHCPreOp, MacaMHCPreOp), (MHCFusedPostPreOp, MacaMHCFusedPostPreOp))
    for base, implementation in pairs:
        inspect.signature(base.forward_native).bind_partial(
            norm_weight=None, norm_eps=0.0
        )
        current = op_registry_oot.get(base.__name__)
        if current is not None and current is not implementation:
            raise RuntimeError(f"Conflicting OOT registration for {base.__name__}")
    with ExitStack() as rollback:
        for base, implementation in pairs:
            if base.__name__ not in op_registry_oot:
                rollback.callback(op_registry_oot.pop, base.__name__, None)
                base.register_oot(implementation)
        rollback.pop_all()


_register_mhc()
