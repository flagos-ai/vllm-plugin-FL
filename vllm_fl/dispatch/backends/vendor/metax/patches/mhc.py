# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Qualified fixed-order FP32 mHC with native layout and precision fallbacks."""

import inspect
from contextlib import ExitStack

import torch

from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_torch
from vllm.model_executor.layers.mhc import (
    MHCFusedPostPreOp,
    MHCPostOp,
    MHCPreOp,
    _apply_mhc_norm,
)

from vllm_fl.dispatch import resolve_op
from vllm_fl.dispatch.config import get_effective_config

logger = init_logger(__name__)


def _mhc_choice(name):
    config = get_current_vllm_config_or_none()
    if config is None or config.model_config is None:
        return None
    text = config.model_config.hf_text_config
    parallel = config.parallel_config
    choice = get_effective_config().get("kernel_launch_configs", {}).get(name)
    if not choice or not choice.get("enabled", False):
        return None
    if (
        getattr(text, "model_type", None)
        not in ("glm5_next", "glm5_next_text", "glm5_next_mtp")
        or parallel.tensor_parallel_size != 8
        or parallel.pipeline_parallel_size != 1
        or "C550" not in torch.cuda.get_device_name()
    ):
        return None
    return choice


class MacaMHCPostOp(MHCPostOp):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        choice = _mhc_choice("mhc_post")
        self._fgv_post_enabled = choice is not None
        if choice is not None:
            from vllm_fl.dispatch.backends.vendor.metax.kernel_tuning import (
                configure_mhc_post_tuning,
            )

            self._post = resolve_op("mhc_post")
            configure_mhc_post_tuning(choice)

    def forward_oot(self, x, residual, post_layer_mix, comb_res_mix):
        qualified = (
            self._fgv_post_enabled
            and residual.ndim == 3
            and residual.shape[1:] == (4, 4096)
            and residual.shape[0] > 0
            and x.shape == (residual.shape[0], 4096)
            and x.dtype == residual.dtype == torch.bfloat16
            and post_layer_mix.dtype == comb_res_mix.dtype == torch.float32
            and x.device.type == "cuda"
            and x.device
            == residual.device
            == post_layer_mix.device
            == comb_res_mix.device
            and x.is_contiguous()
            and residual.is_contiguous()
            and post_layer_mix.is_contiguous()
            and comb_res_mix.is_contiguous()
        )
        if qualified:
            logger.info_once(
                "MetaX GLM5Next mHC post uses FGV HC4/D4096 with FP32 accumulation."
            )
            return self._post(x, residual, post_layer_mix, comb_res_mix)
        # Keep the existing small-batch FP32 path and all unqualified layouts.
        return mhc_post_torch(x, residual, post_layer_mix, comb_res_mix)


class MacaMHCPreOp(MHCPreOp):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        choice = _mhc_choice("mhc_pre")
        self._fgv_pre_enabled = choice is not None
        self._fgv_fixed_projection = False
        self._fgv_norm = None
        if choice is not None:
            from vllm_fl.dispatch.backends.vendor.metax.kernel_tuning import (
                configure_mhc_pre_tuning,
            )

            self._projection = resolve_op("mhc_fp32_projection")
            self._from_projection = resolve_op("mhc_pre_from_projection")
            routes = get_effective_config().get("op_backends", {})
            if "mhc_pre" in routes:
                self._pre = resolve_op("mhc_pre")
                self._fgv_fixed_projection = True
            if "mhc_rms_norm" in routes:
                self._fgv_norm = resolve_op("mhc_rms_norm")
            configure_mhc_pre_tuning(choice)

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
        qualified = (
            getattr(self, "_fgv_pre_enabled", False)
            and residual.ndim == 3
            and residual.shape[1:] == (4, 4096)
            and residual.shape[0] > 0
            and residual.is_contiguous()
            and residual.dtype == torch.bfloat16
            and fn.shape == (24, 16384)
            and fn.dtype == hc_scale.dtype == hc_base.dtype == torch.float32
            and residual.device.type == "cuda"
            and residual.device == fn.device == hc_scale.device == hc_base.device
            and n_splits == 1
        )
        if qualified:
            norm = getattr(self, "_fgv_norm", None)
            use_fused_norm = (
                norm is not None
                and norm_weight is not None
                and norm_weight.shape == (4096,)
                and norm_weight.device == residual.device
                and norm_weight.dtype == torch.bfloat16
                and norm_weight.is_contiguous()
            )

            def normalize(value):
                if use_fused_norm:
                    return norm(value, norm_weight, norm_eps, cast_before_weight=True)
                return _apply_mhc_norm(value, norm_weight, norm_eps)

            if (
                # Use one reduction tree for decode, prefill and partial
                # chunks. Keep only the public FGV API's size limit.
                residual.shape[0] <= 131071
                and fn.is_contiguous()
                and hc_scale.is_contiguous()
                and hc_base.is_contiguous()
                and hc_scale.shape == (3,)
                and hc_base.shape == (24,)
                and getattr(self, "_fgv_fixed_projection", False)
            ):
                logger.info_once(
                    "MetaX GLM5Next mHC uses FGV fixed-order FP32 projection."
                )
                post, comb, value = self._pre(
                    residual,
                    fn,
                    hc_scale,
                    hc_base,
                    rms_eps,
                    hc_pre_eps,
                    hc_sinkhorn_eps,
                    hc_post_mult_value,
                    sinkhorn_repeat,
                    fp32_projection=True,
                )
                return post, comb, normalize(value)

            # Retain vLLM's FP32 projection and the existing native mm provider.
            # FGV consumes its result without converting projection weights.
            def fgv_pre(rows):
                projection = self._projection(rows, fn)
                post, comb, layer_input = self._from_projection(
                    rows,
                    projection,
                    hc_scale,
                    hc_base,
                    rms_eps,
                    hc_pre_eps,
                    hc_sinkhorn_eps,
                    hc_post_mult_value,
                    sinkhorn_repeat,
                )
                return post, comb, normalize(layer_input)

            if residual.shape[0] <= 4:
                # Keep the native one-row projection and norm materialization.
                # Only the pointwise Sinkhorn/mixing work moves into FGV.
                logger.info_once(
                    "MetaX GLM5Next tiny mHC pre uses one-row FP32 projection and FGV epilogue."
                )
                results = [fgv_pre(row) for row in residual.split(1)]
                return tuple(torch.cat(part, dim=0) for part in zip(*results))
            logger.info_once(
                "MetaX GLM5Next mHC pre uses native FP32 projection and FGV fused epilogue."
            )
            return fgv_pre(residual)

        def pre(rows):
            post, comb, layer_input = mhc_pre_torch(
                rows,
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
        self.post = MHCPostOp()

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
        state = self.post(x, residual, post_layer_mix, comb_res_mix)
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
    pairs = (
        (MHCPreOp, MacaMHCPreOp),
        (MHCFusedPostPreOp, MacaMHCFusedPostPreOp),
        (MHCPostOp, MacaMHCPostOp),
    )
    for base, implementation in pairs:
        if base is not MHCPostOp:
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
