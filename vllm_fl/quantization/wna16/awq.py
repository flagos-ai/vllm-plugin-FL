from functools import wraps

import torch

from vllm.model_executor.layers.quantization.auto_awq import (
    AutoAWQConfig,
    AutoAWQLinearMethod,
)
from vllm.model_executor.layers.quantization.moe_wna16 import MoeWNA16Method
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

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


class FLAWQInt8LinearMethod(AutoAWQLinearMethod):
    """Execute FlagOS-Compressor's AWQ W8A16 layout."""

    def apply(self, layer, x, bias=None):
        qweight = layer.qweight.view(torch.uint8)
        qzeros = layer.qzeros.view(torch.uint8)
        codes = qweight.reshape(layer.qweight.shape[0], -1).to(x.dtype)
        zeros = qzeros.reshape(layer.qzeros.shape[0], -1)
        groups = (
            torch.arange(codes.shape[0], device=x.device)
            // self.quant_config.group_size
        )
        weight = codes - zeros.index_select(0, groups).to(x.dtype)
        weight = weight * layer.scales.index_select(0, groups).to(x.dtype)
        output = x.reshape(-1, x.shape[-1]) @ weight
        output = output.reshape(*x.shape[:-1], output.shape[-1])
        return output if bias is None else output + bias


class FLAWQInt8Experts(MoeWNA16Method):
    """Load output-packed AWQ bytes into rank-local WNA16 expert weights."""

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **attrs,
    ):
        super().create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **attrs,
        )
        rank = layer.moe_config.tp_rank
        tp = layer.moe_config.tp_size

        def load(
            param, loaded_weight, weight_name, shard_id, expert_id, return_success=False
        ):
            if shard_id not in ("w1", "w2", "w3"):
                raise ValueError(f"Unexpected AWQ expert projection {shard_id}")
            value = loaded_weight
            if not weight_name.endswith("scales"):
                value = value.contiguous().view(torch.uint8)
            value = value.T
            if layer.group_size_div_factor > 1 and not weight_name.endswith("qweight"):
                value = value.repeat_interleave(layer.group_size_div_factor, dim=1)
            axis = 1 if shard_id == "w2" else 0
            width, remainder = divmod(value.size(axis), tp)
            if remainder:
                raise ValueError(
                    f"{weight_name} cannot be evenly sharded across {tp} ranks"
                )
            source = value.narrow(axis, rank * width, width)
            target = param.data[expert_id]
            if shard_id != "w2":
                target = target.narrow(0, width if shard_id == "w3" else 0, width)
            if source.shape != target.shape:
                raise ValueError(
                    f"{weight_name}: expected {target.shape}, got {source.shape}"
                )
            target.copy_(source)
            return True if return_success else None

        for prefix in ("w13", "w2"):
            for field in ("qweight", "scales", "qzeros"):
                getattr(layer, f"{prefix}_{field}").weight_loader = load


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
    AutoAWQConfig.TYPE_MAP.setdefault(8, scalar_types.uint8)

    @wraps(original)
    def select(config, layer, prefix):
        method = original(config, layer, prefix)
        if config.weight_bits == 8:
            if not isinstance(method, (AutoAWQLinearMethod, MoeWNA16Method)):
                return method
            if (
                config.group_size != 128
                or not config.zero_point
                or str(config.full_config.get("version")).lower() != "gemm"
            ):
                raise ValueError(
                    "FL AWQ W8A16 requires group-128 GEMM with zero points"
                )
            if isinstance(method, AutoAWQLinearMethod):
                if not use_flaggems_op("wna16_linear"):
                    raise ValueError("AWQ W8A16 GEMM requires wna16_linear")
                return FLAWQInt8LinearMethod(config)
            if layer.moe_config.ep_size != 1:
                raise ValueError("AWQ W8A16 expert loading requires EP size 1")
            method = FLAWQInt8Experts(method.quant_config, layer.moe_config)
            if use_flaggems_op(FLAGGEMS_WNA16_MOE_OP):
                experts = PackedWNA16Experts.select(layer, 8, awq_method=method)
                if experts is not None:
                    return experts
            return method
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
