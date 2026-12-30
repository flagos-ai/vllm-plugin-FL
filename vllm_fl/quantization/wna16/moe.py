# Copyright (c) 2026 BAAI. All rights reserved.
"""Select dispatched WNA16 experts for compressed-tensors MoE."""

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


def _should_enable_wna16_moe() -> bool:
    from vllm.platforms import PlatformEnum, current_platform

    from vllm_fl.dispatch import get_policy
    from vllm_fl.utils import is_oot_enabled, use_flaggems_op

    if (
        current_platform._enum != PlatformEnum.OOT
        or current_platform.device_type != "cuda"
    ):
        return False

    # An explicit dispatch order can select vendor or reference implementations
    # even when FlagGems is disabled. Resolve availability at dispatch time.
    op = "fused_moe_wna16"
    if get_policy().get_per_op_order(op):
        return True
    return is_oot_enabled() and use_flaggems_op(op)


def install_fl_wna16_moe_selector() -> bool:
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


__all__ = ["install_fl_wna16_moe_selector"]
