# SPDX-License-Identifier: Apache-2.0
"""MetaX execution for MiMo checkpoints with FP8 linear and MXFP4 MoE weights."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase, RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import (
    get_quantization_config,
    register_quantization_config,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig

logger = init_logger("vllm.vllm_fl.quantization.mimo_mxfp4")

QUANTIZATION_NAME = "metax_mimo_mxfp4"
_GROUP_SIZE = 32


def _matches_checkpoint(config: object) -> bool:
    return (
        isinstance(config, dict)
        and config.get("quant_method") == "fp8"
        and config.get("store_dtype") == "mxfp4"
        and config.get("mxfp4_block_size") == _GROUP_SIZE
    )


class MetaXMiMoMxfp4Config(Fp8Config):
    """Load FP8 linear weights for BF16 compute alongside MXFP4 experts."""

    def __init__(self, fp8_config: Fp8Config) -> None:
        self.__dict__.update(fp8_config.__dict__)

    @classmethod
    def get_name(cls) -> str:
        return QUANTIZATION_NAME

    @classmethod
    def get_min_capability(cls) -> int:
        # Device selection uses the MetaX vendor and C550 model name.
        return 0

    @classmethod
    def from_config(cls, config: dict) -> MetaXMiMoMxfp4Config:
        if not _matches_checkpoint(config):
            raise ValueError("Expected an FP8 MiMo checkpoint with group-32 MXFP4 experts.")
        return cls(Fp8Config.from_config(config))

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        if isinstance(layer, RoutedExperts) and not is_layer_skipped(
            prefix=prefix,
            ignored_layers=self.ignored_layers,
            fused_mapping=self.packed_modules_mapping,
        ):
            if os.environ.get("FLAGGEMS_VLLM_MOE_INT8") == "1":
                from .mimo_int8 import MetaXMiMoInt8MoEMethod

                logger.info("Selected native MiMo W8A8 expert execution for %s", prefix)
                return MetaXMiMoInt8MoEMethod(layer.moe_config)
            raise NotImplementedError("This adapter requires an offline W8A8 bank")
        if (
            isinstance(layer, LinearBase)
            and self.is_checkpoint_fp8_serialized
            and self.weight_block_size is not None
            and not is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            )
        ):
            # This checkpoint's store_dtype applies to experts only.
            from vllm_fl.models.qwen3_8_flash_next.gpu.fp8_fallback import (
                QwenFp8Bf16LinearMethod,
            )

            logger.info_once("MiMo uses BF16 linear compute for checkpoint FP8 blocks.")
            return QwenFp8Bf16LinearMethod(self)
        return super().get_quant_method(layer, prefix)


class MetaXMiMoMxfp4MoEMethod(FusedMoEMethodBase):
    """Describe packed checkpoint tensors before the bank loader replaces them."""

    def __init__(self, moe: FusedMoEConfig) -> None:
        super().__init__(moe)
        parallel = moe.moe_parallel_config
        if parallel.use_ep or parallel.dp_size != 1 or parallel.pcp_size != 1:
            raise NotImplementedError("MetaX MiMo MXFP4 supports pure tensor parallelism.")
        if (
            moe.activation != MoEActivation.SILU
            or moe.has_bias
            or moe.swiglu_limit is not None
            or moe.in_dtype not in (torch.bfloat16, torch.float16)
        ):
            raise NotImplementedError(
                "MetaX MiMo MXFP4 requires BF16 or FP16 activations and unclamped "
                "SwiGLU without expert biases."
            )
        self._kernel = None

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        logger.info(
            "MiMo MXFP4 diagnostic: MetaXMiMoMxfp4MoEMethod.create_weights "
            "for %s (experts=%d, hidden=%d, intermediate_per_partition=%d)",
            layer.layer_name,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
        )
        # The allocation routine has no backend dependency. Its constructor
        # performs native oracle selection, so only reuse the allocation method.
        Mxfp4MoEMethod.create_weights(
            self,
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )

    def get_fused_moe_quant_config(self, layer: RoutedExperts) -> None:
        # The kernel consumes raw packed weights and scales without a modular
        # prepare/finalize quantization configuration on the pure TP path.
        return None

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        raise NotImplementedError("Packed source is not an execution format")

    def apply(self, *args, **kwargs):
        raise NotImplementedError("Select the W8A8 method before execution")


def register_mimo_mxfp4_config() -> None:
    register_quantization_config(QUANTIZATION_NAME)(MetaXMiMoMxfp4Config)


def with_platform_quantization(vllm_config: VllmConfig, platform) -> None:
    """Select the MetaX implementation before constructing MiMo layers."""
    model_config = vllm_config.model_config
    fp8_config = vllm_config.quant_config
    if model_config is None or type(fp8_config) is not Fp8Config:
        return

    hf_config = model_config.hf_text_config
    if hf_config.model_type != "mimo_v2" or not _matches_checkpoint(
        getattr(hf_config, "quantization_config", None)
    ):
        return
    if "c550" not in platform.torch_device_fn.get_device_properties(0).name.lower():
        return

    config_cls = get_quantization_config(QUANTIZATION_NAME)
    vllm_config.quant_config = config_cls(fp8_config)
    logger.info_once("Enabled FlagGems-vLLM MXFP4 W4A16 experts for MiMo on MetaX C550.")
