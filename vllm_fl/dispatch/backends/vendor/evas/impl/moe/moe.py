# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Route vLLM 0.32 block-scaled FP8 MoE to the Evas experts."""

from functools import wraps
from importlib import import_module

from vllm.logger import init_logger

_ADAPTER_MARKER = "_vllm_fl_evas_fp8_block_moe_v032"
_ORACLE_MODULE = "vllm.model_executor.layers.fused_moe.oracle.fp8"
_SCHEME_MODULE = "vllm.model_executor.layers.quantization.fp8"
# Reuse the repository's existing MoE policy key so current platform
# blacklists/whitelists keep governing the whole FL MoE pipeline.
FLAGGEMS_FP8_BLOCK_MOE_OP = "fused_moe"
logger = init_logger(__name__)


def install_evas_fp8_block_moe_selector() -> bool:
    """Prefer the Evas experts for block FP8 MoE on LPU."""
    from ...patches._patch_utils import record_binding

    oracle_module = import_module(_ORACLE_MODULE)
    scheme_module = import_module(_SCHEME_MODULE)

    current_selector = oracle_module.select_fp8_moe_backend
    if getattr(current_selector, _ADAPTER_MARKER, False):
        if (
            getattr(scheme_module, "select_fp8_moe_backend", None)
            is not current_selector
        ):
            record_binding(scheme_module, "select_fp8_moe_backend")
            scheme_module.select_fp8_moe_backend = current_selector
        return True

    def select_fp8_moe_backend_fl(
        config,
        weight_key=None,
        activation_key=None,
        allow_vllm_cutlass: bool = False,
    ):
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kFp8Dynamic128Sym,
            kFp8Static128BlockSym,
        )
        from vllm.platforms import current_platform

        from vllm_fl.utils import is_oot_enabled, use_flaggems_op

        canonical_block = (
            weight_key == kFp8Static128BlockSym and activation_key == kFp8Dynamic128Sym
        )
        use_fl = (
            canonical_block
            and getattr(config, "moe_backend", "auto") == "auto"
            and current_platform.device_type == "lpu"
            and is_oot_enabled()
        )
        if use_fl:
            if not use_flaggems_op(FLAGGEMS_FP8_BLOCK_MOE_OP):
                raise RuntimeError(
                    "EVAS FP8 block MoE requires fused_moe to be enabled"
                )
            if getattr(config, "is_lora_enabled", False):
                raise NotImplementedError(
                    "The Evas FP8 block MoE adapter does not support LoRA"
                )
            if config.moe_parallel_config.use_batched_activation_format:
                raise ValueError(
                    "FL FP8 block MoE currently requires the standard activation "
                    "format; batched-experts dispatch is not supported"
                )

            if config.moe_parallel_config.use_all2all_kernels:
                raise ValueError(
                    "EVAS FP8 block MoE does not support all-to-all dispatch"
                )

            from .moe_experts import EvasFP8BlockExperts

            logger.info_once("Using Evas FP8 block MoE experts.")
            return (
                oracle_module.Fp8MoeBackend.TRITON,
                EvasFP8BlockExperts,
            )

        return current_selector(
            config,
            weight_key=weight_key,
            activation_key=activation_key,
            allow_vllm_cutlass=allow_vllm_cutlass,
        )

    # Both fresh conversion and preprocessed reload build the kernel here.
    # The factory itself receives scales, but has no access to the layer weights.
    init_moe_kernel = scheme_module.Fp8MoEMethod._init_moe_kernel

    @wraps(init_moe_kernel)
    def init_moe_kernel_fl(method, layer):
        from .moe_experts import EvasFP8BlockExperts

        init_moe_kernel(method, layer)
        if method.experts_cls is EvasFP8BlockExperts:
            try:
                method.moe_kernel.fused_experts.bind_loaded_weights(
                    layer.w13_weight, layer.w2_weight
                )
            except Exception:
                method.moe_kernel = None
                raise

    record_binding(scheme_module.Fp8MoEMethod, "_init_moe_kernel")
    scheme_module.Fp8MoEMethod._init_moe_kernel = init_moe_kernel_fl
    setattr(select_fp8_moe_backend_fl, _ADAPTER_MARKER, True)
    record_binding(oracle_module, "select_fp8_moe_backend")
    oracle_module.select_fp8_moe_backend = select_fp8_moe_backend_fl
    # The FP8 quant method imported the selector by name.
    record_binding(scheme_module, "select_fp8_moe_backend")
    scheme_module.select_fp8_moe_backend = select_fp8_moe_backend_fl
    return True


__all__ = [
    "FLAGGEMS_FP8_BLOCK_MOE_OP",
    "install_evas_fp8_block_moe_selector",
]
