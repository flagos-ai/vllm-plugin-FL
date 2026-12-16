from functools import wraps

import torch

from vllm.model_executor.layers.quantization.auto_awq import (
    AutoAWQConfig,
    AutoAWQLinearMethod,
)
from vllm.model_executor.layers.quantization.moe_wna16 import MoeWNA16Method
from vllm.platforms import current_platform

from .kernel.w4a16_gemm import fl_triton_w4a16_gemm
from .packed_experts import PackedWNA16Experts
from vllm_fl.utils import is_oot_enabled, use_flaggems_op

FLAGGEMS_WNA16_MOE_OP = "wna16_moe"


class FLAWQInt4LinearMethod(AutoAWQLinearMethod):
    """Reorder AWQ output nibbles once after loading each TP shard."""

    def process_weights_after_loading(self, layer):
        super().process_weights_after_loading(layer)
        for name in ("qweight", "qzeros"):
            words = getattr(layer, name)
            packed = torch.zeros_like(words)
            for target, source in enumerate((0, 4, 1, 5, 2, 6, 3, 7)):
                packed.bitwise_or_(((words >> (4 * source)) & 15) << (4 * target))
            setattr(
                layer,
                name,
                torch.nn.Parameter(packed.contiguous(), requires_grad=False),
            )

    def apply(self, layer, x, bias=None):
        inputs = x.reshape(-1, x.shape[-1]).contiguous()
        output = fl_triton_w4a16_gemm(
            inputs, layer.qweight, layer.scales, layer.qzeros, 128
        )
        output = output.reshape(*x.shape[:-1], output.shape[-1])
        return output if bias is None else output + bias


def install_awq_selector() -> None:
    """Preserve upstream skips and specialize supported AWQ GEMM methods."""
    if not (
        is_oot_enabled()
        and current_platform.is_out_of_tree()
        and getattr(current_platform, "vendor_name", None) == "hygon"
    ):
        return
    original = AutoAWQConfig.get_quant_method
    if getattr(original, "_fl_wna16", False):
        return

    @wraps(original)
    def select(config, layer, prefix):
        method = original(config, layer, prefix)
        if not (
            current_platform.is_out_of_tree()
            and is_oot_enabled()
            and (current_platform.is_rocm() or current_platform.is_cuda())
            and config.weight_bits == 4
            and config.group_size == 128
            and config.zero_point
            and str(config.full_config.get("version")).lower() == "gemm"
        ):
            return method
        if type(method) is AutoAWQLinearMethod and use_flaggems_op("wna16_linear"):
            return FLAWQInt4LinearMethod(config)
        if type(method) is MoeWNA16Method and use_flaggems_op(FLAGGEMS_WNA16_MOE_OP):
            experts = PackedWNA16Experts.select(
                layer, config.weight_bits, awq_method=method
            )
            if experts is not None:
                return experts
        return method

    select._fl_wna16 = True
    AutoAWQConfig.get_quant_method = select
