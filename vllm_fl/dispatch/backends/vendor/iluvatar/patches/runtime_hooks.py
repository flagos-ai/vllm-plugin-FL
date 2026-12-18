# SPDX-License-Identifier: Apache-2.0
"""Declarative thin-backend runtime hooks assembling shared `vllm_fl` engines for Iluvatar BI-V150 (`ivcore11`).

Keeps hardware-specific code strictly confined to configuration constants and
FlagGems `_iluvatar` kernel handles while delegating FX graph fusion, load-time
`QuaRot-R2` / `0-ulp` dyadic quantization, 12-in-1 step preparation, HBM block
coalescing, and chunked sort-free sampling to vendor-neutral `vllm_fl` modules.
"""

from __future__ import annotations

import logging
from functools import wraps
from typing import Any

import torch
from flag_gems.runtime.backend._iluvatar.deprecated.paged_gqa_attention import (
    prepare_attention_kernels,
)
from flag_gems.runtime.backend._iluvatar.deprecated.topp_sampling import (
    fl_apply_temperature,
    fl_fast_topp_gumbel_sample,
    prewarm_topp_sampler,
)
from flag_gems.runtime.backend._iluvatar.ops.quant_gemm import prewarm_quant_layer

from .kv_cache_k8v4 import (
    enable_auto_iluvatar_kv_cache_config,
)
from vllm_fl.compilation.post_grad import register_post_grad_passes
from vllm_fl.compilation.quant_fusion_pass import QuantFusionConfig, QuantFusionPass
from vllm_fl.compilation.rope_kv_fusion_pass import RopeKvFusionPass
from vllm_fl.quantization.minicpm5 import mark_minicpm5_enabled, minicpm5_enabled
from vllm_fl.quantization.quant_transform import (
    QuantTransformConfig,
    apply_online_quant_transform,
    has_qk_norm,
    resolve_attn_geometry,
)
from vllm_fl.worker.locality_block_queue import install_locality_free_block_queue
from vllm_fl.worker.sampler import install_sort_free_sampler_hooks
from vllm_fl.worker.step_prep import StepPrepConfig, install_step_prep

logger = logging.getLogger(__name__)
# Post-grad FX fusion policy for Iluvatar BI-V150 (`ivcore11`): enable Hadamard
# rotation on RMSNorm/SwiGLU paths and interleaved SwiGLU fusion.
# Attention-output quantization fusion stays off: its legacy rewrite produced
# incorrect text under vLLM 0.32 compiled execution.
_ILUVATAR_FUSION_CFG = QuantFusionConfig(
    norm_do_hadamard=True,
    down_do_hadamard=True,
    down_num_scale_groups=1,
    fuse_interleaved_swiglu=True,
    # The legacy attention-output rewrite is not safe with vLLM 0.32's
    # Inductor partition/capture execution. Keep native attention boundaries
    # and quantize their BF16 outputs separately; RMSNorm/RoPE fusions remain.
    fuse_attn_out_quant=False,
)
# Stage Prefill-over-Decode (POD) sub-batch horizons during step preparation.
_ILUVATAR_STEP_PREP_CFG = StepPrepConfig(enable_pod_horizon=True)


def _iluvatar_extra_prewarm(unique_cfgs: Any, attn_sig: Any, sampler_sig: Any) -> None:
    """Pre-compile and warm up GEMM, K8V4 Paged Attention, and Top-P kernels prior to graph capture."""
    for cfg, (c_dev, c_dt) in unique_cfgs.items():
        prewarm_quant_layer(cfg, c_dev, c_dt)
    if attn_sig is not None:
        prepare_attention_kernels(
            attn_sig[0],
            num_heads=attn_sig[1],
            num_kv_heads=attn_sig[2],
            head_dim=attn_sig[3],
            use_k8v4=True,
        )
    if sampler_sig is not None:
        prewarm_topp_sampler(*sampler_sig)


_ILUVATAR_QUANT_CFG = QuantTransformConfig(
    norm_do_hadamard=True,
    down_do_hadamard=True,
    down_num_scale_groups=1,
    untied_lm_head_w8a8=True,
    alpha_min=0.85,
    extra_prewarm_fn=_iluvatar_extra_prewarm,
)


def _install_sampler() -> None:
    """Bind Iluvatar FlagGems sort-free Top-P / Gumbel-Max and temperature kernels to `Sampler`."""
    install_sort_free_sampler_hooks(
        fl_fast_topp_gumbel_sample,
        apply_temp_fn=fl_apply_temperature,
        prewarm_fn=prewarm_topp_sampler,
    )


def configure_iluvatar_minicpm5(vllm_config: Any) -> None:
    cache = vllm_config.cache_config
    if cache.cache_dtype == "auto":
        if not enable_auto_iluvatar_kv_cache_config(vllm_config):
            return
    elif cache.cache_dtype != "int8_per_token_head" or cache.block_size != 16:
        return
    install_locality_free_block_queue()
    register_post_grad_passes(
        vllm_config,
        QuantFusionPass(_ILUVATAR_FUSION_CFG),
        RopeKvFusionPass(
            rope_kv_op="vllm::fused_rope_and_cache_k8v4.default",
            qk_norm_rope_kv_op="vllm::fused_qk_norm_rope_and_cache_k8v4.default",
        ),
    )
    mark_minicpm5_enabled(vllm_config, "iluvatar")


def install_iluvatar_runtime_hooks() -> None:
    """Install MiniCPM5 hooks in a BI-V150 worker."""
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader

    _install_sampler()
    install_step_prep(_ILUVATAR_STEP_PREP_CFG)
    loader_cls = BaseModelLoader
    if not getattr(loader_cls.load_model, "_fl_iluvatar_patched", False):
        orig_load = loader_cls.load_model

        @wraps(orig_load)
        def _load_and_quantize(
            self: Any, vllm_config: Any, model_config: Any, prefix: str = ""
        ) -> torch.nn.Module:
            load_dummy = (
                type(self).__name__ == "DummyModelLoader"
                or str(
                    getattr(getattr(self, "load_config", None), "load_format", "")
                ).lower()
                == "dummy"
                or str(
                    getattr(
                        getattr(vllm_config, "load_config", None), "load_format", ""
                    )
                ).lower()
                == "dummy"
            )
            model = orig_load(self, vllm_config, model_config, prefix=prefix)
            eff_mc = model_config or getattr(vllm_config, "model_config", None)
            if not load_dummy and minicpm5_enabled(vllm_config, "iluvatar"):
                apply_online_quant_transform(model, eff_mc, _ILUVATAR_QUANT_CFG)
                # Prewarm the 5-in-1 QK-Norm+RoPE+K8V4 kernel variant when the model uses per-head QK-Norm.
                layers = getattr(getattr(model, "model", model), "layers", None)
                attn0 = getattr(layers[0], "self_attn", None) if layers else None
                if (
                    attn0 is not None
                    and has_qk_norm(attn0)
                    and (g0 := resolve_attn_geometry(attn0)) is not None
                ):
                    p0 = next(model.parameters(), None)
                    if p0 is not None and p0.is_cuda:
                        prepare_attention_kernels(
                            p0.device,
                            num_heads=g0[0],
                            num_kv_heads=g0[1],
                            head_dim=g0[2],
                            use_k8v4=True,
                            has_qk_norm=True,
                        )
            return model

        _load_and_quantize._fl_iluvatar_patched = True
        loader_cls.load_model = _load_and_quantize
