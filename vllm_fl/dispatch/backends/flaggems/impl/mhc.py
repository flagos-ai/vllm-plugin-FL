# SPDX-License-Identifier: Apache-2.0
"""GLM mHC bindings for Triton builds without the FlagTree HC4 launcher."""

from functools import partial
from importlib.util import find_spec

import torch
import triton

from vllm_fl.dispatch.capabilities import get_flaggems_vllm_operator


def _uses_portable_post(x, residual, post_layer_mix, comb_res_mix):
    return (
        residual.device.type == "cuda"
        and residual.ndim == 3
        and residual.shape[1] == 4
        and residual.dtype == torch.bfloat16
        and residual.is_contiguous()
        and x.is_contiguous()
        and post_layer_mix.is_contiguous()
        and x.shape == (residual.shape[0], residual.shape[2])
        and post_layer_mix.shape in (residual.shape[:2], (*residual.shape[:2], 1))
        and comb_res_mix.shape == (*residual.shape[:2], residual.shape[1])
    )


def _post(public, x, residual, post_layer_mix, comb_res_mix):
    if _uses_portable_post(x, residual, post_layer_mix, comb_res_mix):
        from flag_gems.fused.mhc import mhc_post

        return mhc_post(x, residual, post_layer_mix, comb_res_mix)
    return public(x, residual, post_layer_mix, comb_res_mix)


def _fused(
    public,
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
    pre_args = (
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        n_splits,
    )
    if not _uses_portable_post(x, residual, post_layer_mix, comb_res_mix):
        return public(
            x,
            residual,
            post_layer_mix,
            comb_res_mix,
            *pre_args,
            tile_n,
            norm_weight,
            norm_eps,
        )
    if norm_weight is not None and (
        norm_weight.shape != (residual.shape[-1],)
        or norm_weight.device != residual.device
    ):
        raise ValueError("MHC norm weight shape/device mismatch")
    from flag_gems.fused.mhc import mhc_post

    result = mhc_post(x, residual, post_layer_mix, comb_res_mix)
    pre = get_flaggems_vllm_operator("mhc_pre_with_norm")
    return result, *pre(result, *pre_args, norm_weight, norm_eps)


def bind_mhc_post(name, public):
    autotuning = getattr(getattr(triton, "knobs", None), "autotuning", None)
    if hasattr(autotuning, "adjust_block_size") and find_spec(
        "triton._flagtree_backend"
    ):
        return public
    return partial(_post if name == "mhc_post" else _fused, public)
