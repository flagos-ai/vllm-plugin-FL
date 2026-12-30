# Copyright (c) 2026 BAAI. All rights reserved.
"""Select dispatched WNA16 experts for compressed-tensors, GPTQ and AWQ MoE."""

from functools import wraps

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQConfig
from vllm.model_executor.layers.quantization.utils.gptq_utils import (
    get_dynamic_override,
)

from .packed import is_supported_gptq, supports_wna16_platform
from vllm_fl.utils import (
    get_flag_gems_whitelist_blacklist,
    is_oot_enabled,
    use_flaggems_op,
)

logger = init_logger(__name__)


def _should_enable_wna16_moe() -> bool:
    from vllm_fl.dispatch import get_policy

    if not supports_wna16_platform():
        return False

    # An explicit dispatch order can select vendor or reference implementations
    # even when FlagGems is disabled. Resolve availability at dispatch time.
    op = "fused_moe_wna16"
    if get_policy().get_per_op_order(op):
        return True
    return is_oot_enabled() and use_flaggems_op(op)


def should_enable_packed_wna16_moe() -> bool:
    """Honor the packed adapter switch independently of the chosen provider."""
    if not is_oot_enabled() or not _should_enable_wna16_moe():
        return False
    # wna16_moe controls the adapter. fused_moe_wna16 names the dispatched op.
    whitelist, blacklist = get_flag_gems_whitelist_blacklist()
    if whitelist is not None:
        return "wna16_moe" in whitelist
    return not blacklist or "wna16_moe" not in blacklist


def _install_compressed_tensors_moe_selector() -> bool:
    """Install modular experts for the standard packed W4A16 scheme."""
    if not _should_enable_wna16_moe():
        return False

    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        compressed_tensors_moe,
        compressed_tensors_moe_wna16,
    )

    scheme = compressed_tensors_moe_wna16.CompressedTensorsWNA16MoEMethod
    process_weights = scheme.process_weights_after_loading
    if getattr(process_weights, "_vllm_fl_wna16_moe_patched", False):
        return True
    # The upstream shape check can select Marlin even when its kernel is absent.
    marlin = getattr(torch.ops._moe_C, "moe_wna16_marlin_gemm", None)
    if marlin is None or not marlin.default.has_kernel_for_dispatch_key("CUDA"):
        compressed_tensors_moe.check_moe_marlin_supports_layer = (
            lambda layer, group_size: False
        )

    native_apply = scheme.apply

    def process_weights_after_loading_fl(self, layer):
        process_weights(self, layer)
        if (
            type(self) is not scheme
            or self.num_bits != 4
            or self.moe.is_lora_enabled
            or self.moe.moe_parallel_config.use_batched_activation_format
            or (layer.apply_router_weight_on_input and self.moe.experts_per_token > 1)
        ):
            return

        from vllm.model_executor.layers.fused_moe.all2all_utils import (
            maybe_make_prepare_finalize,
        )
        from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel

        from vllm_fl.quantization.wna16.moe_experts import FLWNA16Experts

        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        prepare_finalize = maybe_make_prepare_finalize(
            self.moe,
            self.moe_quant_config,
            layer._expert_routing_tables(),
            allow_new_interface=True,
        )
        experts = FLWNA16Experts(
            moe_config=self.moe, quant_config=self.moe_quant_config
        )
        self.moe_kernel = FusedMoEKernel(prepare_finalize, experts)
        logger.info_once("Using FL W4A16 MoE experts.")

    def apply_fl(
        self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
    ):
        if self.moe_kernel is None or type(self) is not scheme:
            return native_apply(
                self,
                layer,
                x,
                topk_weights,
                topk_ids,
                shared_experts,
                shared_experts_input,
            )
        return self.moe_kernel.apply(
            x,
            layer.w13_weight_packed,
            layer.w2_weight_packed,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )

    process_weights_after_loading_fl._vllm_fl_wna16_moe_patched = True
    scheme.process_weights_after_loading = process_weights_after_loading_fl
    scheme.apply = apply_fl
    return True


def _install_gptq_moe_selector() -> None:
    """Select a supported packed GPTQ expert method at model construction."""
    original = AutoGPTQConfig.get_quant_method
    if getattr(original, "_fl_wna16", False):
        return

    @wraps(original)
    def select(config: AutoGPTQConfig, layer: torch.nn.Module, prefix: str):
        if not isinstance(layer, RoutedExperts):
            return original(config, layer, prefix)

        use_fl = (
            is_supported_gptq(config)
            and get_dynamic_override(config, prefix) is None
            and should_enable_packed_wna16_moe()
        )
        if use_fl:
            from .moe_experts import FLPackedWNA16ActOrderExperts, FLPackedWNA16Experts

            experts_cls = (
                FLPackedWNA16ActOrderExperts
                if config.desc_act
                else FLPackedWNA16Experts
            )
            experts = experts_cls.select(layer, config.weight_bits, config.group_size)
            if experts is not None:
                logger.info_once(
                    "Using %s for GPTQ INT%d MoE.",
                    experts_cls.__name__,
                    config.weight_bits,
                )
                return experts
            logger.info_once(
                "Using native vLLM GPTQ W%dA16 MoE selection.", config.weight_bits
            )
        return original(config, layer, prefix)

    select._fl_wna16 = True
    AutoGPTQConfig.get_quant_method = select


def install_fl_wna16_moe_selector() -> bool:
    """Install each selector independently, preserving explicit dispatch orders."""
    installed = _install_compressed_tensors_moe_selector()
    if should_enable_packed_wna16_moe():
        _install_gptq_moe_selector()
        return True
    return installed


__all__ = ["install_fl_wna16_moe_selector"]
