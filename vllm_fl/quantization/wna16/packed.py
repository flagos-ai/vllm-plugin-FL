# Copyright (c) 2026 BAAI. All rights reserved.

"""Recognize packed checkpoints and load rank-local WNA16 expert weights."""

from __future__ import annotations

from functools import wraps

import torch

from vllm.config.vllm import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.auto_awq import (
    AutoAWQConfig,
    AutoAWQLinearMethod,
)
from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQConfig
from vllm.model_executor.layers.quantization.moe_wna16 import MoeWNA16Method
from vllm.scalar_type import scalar_types

from vllm_fl.utils import is_oot_enabled, use_flaggems_op

logger = init_logger(__name__)
PACKED_WNA16_SUPPORTED_GROUP_SIZES = (128,)
# GPTQ v1 stores the symmetric zero point minus one in each packed lane.
GPTQ_ZERO_WORD = {4: 0x77777777, 8: 0x7F7F7F7F}
GPTQ_FIELDS = ("qweight", "qzeros", "scales", "g_idx")
EXPERT_PROJECTIONS = ("w1", "w2", "w3")


def supports_wna16_platform() -> bool:
    from vllm.platforms import current_platform

    return (
        current_platform.is_out_of_tree()
        and getattr(current_platform, "device_type", None) == "cuda"
    )


def is_supported_gptq(config: object) -> bool:
    """Accept AutoGPTQ layouts, including compatible AutoRound exports."""
    return (
        isinstance(config, AutoGPTQConfig)
        and config.is_sym
        and config.group_size in PACKED_WNA16_SUPPORTED_GROUP_SIZES
        and (
            config.weight_bits == 4
            or (
                config.weight_bits == 8
                and config.full_config.get("checkpoint_format") == "gptq"
            )
        )
    )


def is_gptq_linear(bits: int) -> bool:
    # MPLinearLayerConfig alone cannot distinguish checkpoint packing conventions.
    context = get_current_vllm_config_or_none()
    config = getattr(context, "quant_config", None)
    return is_supported_gptq(config) and config.weight_bits == bits


def supports_grouped_shard(
    intermediate_size: int, tp_size: int, group_size: int
) -> bool:
    """Each rank must own complete groups of down-projection inputs."""
    return (
        group_size in PACKED_WNA16_SUPPORTED_GROUP_SIZES
        and tp_size > 0
        and intermediate_size > 0
        and intermediate_size % (tp_size * group_size) == 0
    )


def sorted_channels(
    projection: dict[str, torch.Tensor], bits: int, group_size: int
) -> torch.Tensor:
    per_word = 32 // bits
    groups = projection["g_idx"]
    qweight = projection["qweight"]
    scales = projection["scales"]
    zeros = projection["qzeros"]
    k, n = groups.numel(), qweight.size(1)
    if (
        groups.shape != (k,)
        or groups.dtype != torch.int32
        or k % group_size
        or qweight.dtype != torch.int32
        or qweight.shape != (k // per_word, n)
        or scales.shape != (k // group_size, n)
        or zeros.dtype != torch.int32
        or zeros.shape != (k // group_size, n // per_word)
        or not (zeros == GPTQ_ZERO_WORD[bits]).all()
    ):
        raise ValueError("Expected symmetric grouped AutoGPTQ projection")
    order = groups.argsort(stable=True)
    if not torch.equal(
        groups[order], torch.arange(k, device=qweight.device) // group_size
    ):
        raise ValueError("Incomplete activation-order groups")
    return order


def pack_projection(
    projection: dict[str, torch.Tensor],
    inputs: torch.Tensor,
    outputs: torch.Tensor,
    bits: int,
) -> torch.Tensor:
    """Convert input-packed GPTQ words to output-major bytes."""
    words = projection["qweight"].index_select(1, outputs)
    if bits == 8:
        return words.T.contiguous().view(torch.uint8).index_select(1, inputs)
    codes = (words[inputs // 8] >> ((inputs % 8) * 4)[:, None]) & 15
    return (codes[::2] | (codes[1::2] << 4)).T.to(torch.uint8).contiguous()


def prepare_expert(
    expert: dict[str, dict[str, torch.Tensor]],
    tp_rank: int,
    tp_size: int,
    dtype: torch.dtype,
    bits: int,
    group_size: int,
) -> tuple[torch.Tensor, ...]:
    """Keep gate/up outputs aligned with the sorted input groups of down."""
    gate, up, down = (expert[name] for name in ("w1", "w3", "w2"))
    order = sorted_channels(gate, bits, group_size)
    if not torch.equal(order, sorted_channels(up, bits, group_size)):
        raise ValueError("Fused gate/up requires matching expert input groups")
    intermediate_order = sorted_channels(down, bits, group_size)
    intermediate = len(intermediate_order)
    if not 0 <= tp_rank < tp_size or not supports_grouped_shard(
        intermediate, tp_size, group_size
    ):
        raise ValueError("TP shard must contain complete sorted down groups")
    if (
        gate["qweight"].size(1) != intermediate
        or up["qweight"].size(1) != intermediate
        or down["qweight"].size(1) != len(order)
    ):
        raise ValueError("Incompatible gate/up and down projection shapes")
    # Keep down scales local. Its permutation also determines which gate/up
    # outputs this rank must compute before the activation.
    width = intermediate // tp_size
    start = tp_rank * width
    selected = intermediate_order[start : start + width]
    outputs = torch.arange(len(order), device=order.device)
    w13 = torch.cat(
        [pack_projection(branch, order, selected, bits) for branch in (gate, up)]
    )
    s13 = torch.cat([branch["scales"][:, selected].T for branch in (gate, up)])
    w2 = pack_projection(down, selected, outputs, bits)
    s2 = down["scales"][start // group_size : (start + width) // group_size].T
    return (
        order.to(torch.int32),
        w13,
        w2,
        s13.to(dtype).contiguous(),
        s2.to(dtype).contiguous(),
    )


def local_tensor(
    value: torch.Tensor,
    field: str,
    shard: str,
    tp_rank: int,
    tp_size: int,
    bits: int,
    group_size: int,
    hidden_size: int,
    intermediate_size: int,
) -> torch.Tensor | None:
    """Slice contiguous GPTQ groups on the projection's TP partition axis."""
    per_word = 32 // bits
    down = shard == "w2"
    k, n = (
        (intermediate_size, hidden_size) if down else (hidden_size, intermediate_size)
    )
    shapes = {
        "g_idx": (k,),
        "qzeros": (k // group_size, n // per_word),
        "qweight": (k // per_word, n),
        "scales": (k // group_size, n),
    }
    if (
        not 0 <= tp_rank < tp_size
        or not supports_grouped_shard(intermediate_size, tp_size, group_size)
        or field not in shapes
        or value.shape != shapes[field]
    ):
        raise ValueError(f"Unexpected {shard}.{field} shape {value.shape} or TP shard")
    if field != "scales" and value.dtype != torch.int32:
        raise ValueError(f"Expected packed GPTQ int32 for {field}")
    if field == "g_idx":
        expected = torch.arange(k, device=value.device, dtype=value.dtype) // group_size
        if not torch.equal(value, expected):
            raise ValueError("Noncanonical group index in no-act-order weights")
        return None
    if field == "qzeros":
        if not torch.all(value == GPTQ_ZERO_WORD[bits]):
            raise ValueError("Expected symmetric GPTQ zero point")
        return None
    axis = 0 if down else 1
    width = value.shape[axis] // tp_size
    transposed = value.narrow(axis, tp_rank * width, width).T.contiguous()
    return transposed.view(torch.uint8) if field == "qweight" else transposed


class FLAWQW8A16MoEMethod(MoeWNA16Method):
    """Load output-packed AWQ bytes into rank-local WNA16 expert weights."""

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **attrs,
    ) -> None:
        super().create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **attrs,
        )
        tp_rank = layer.moe_config.tp_rank
        tp_size = layer.moe_config.tp_size

        def load(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: int,
            return_success: bool = False,
        ) -> bool | None:
            if shard_id not in EXPERT_PROJECTIONS or not 0 <= expert_id < num_experts:
                raise ValueError(
                    f"Unexpected AWQ expert {expert_id} projection {shard_id}"
                )
            value = loaded_weight
            if not weight_name.endswith("scales"):
                value = value.contiguous().view(torch.uint8)
            value = value.T
            if layer.group_size_div_factor > 1 and not weight_name.endswith("qweight"):
                value = value.repeat_interleave(layer.group_size_div_factor, dim=1)
            axis = 1 if shard_id == "w2" else 0
            width, remainder = divmod(value.size(axis), tp_size)
            if remainder:
                raise ValueError(
                    f"{weight_name} cannot be evenly sharded across {tp_size} ranks"
                )
            source = value.narrow(axis, tp_rank * width, width)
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


def install_packed_wna16_scheme() -> bool:
    """Extend AutoAWQ GEMM selection without changing skipped or native layers."""
    if not supports_wna16_platform() or not is_oot_enabled():
        return False

    original = AutoAWQConfig.get_quant_method
    if getattr(original, "_fl_wna16", False):
        return True
    AutoAWQConfig.TYPE_MAP.setdefault(8, scalar_types.uint8)

    @wraps(original)
    def select(config: AutoAWQConfig, layer: torch.nn.Module, prefix: str):
        method = original(config, layer, prefix)
        if type(method) not in (AutoAWQLinearMethod, MoeWNA16Method):
            return method
        bits = config.weight_bits
        if (
            bits not in (4, 8)
            or config.group_size not in PACKED_WNA16_SUPPORTED_GROUP_SIZES
            or not config.zero_point
            or str(config.full_config.get("version")).lower() != "gemm"
        ):
            if bits == 8:
                raise ValueError(
                    "FL AWQ W8A16 requires GEMM with zero points and a group "
                    f"size in {PACKED_WNA16_SUPPORTED_GROUP_SIZES}"
                )
            return method

        if type(method) is AutoAWQLinearMethod:
            from .linear import FLAWQW4A16LinearMethod, FLAWQW8A16LinearMethod

            if use_flaggems_op("wna16_linear"):
                return (
                    FLAWQW4A16LinearMethod(config)
                    if bits == 4
                    else FLAWQW8A16LinearMethod(config)
                )
            if bits == 8:
                raise ValueError("AWQ W8A16 GEMM requires wna16_linear")
            return method

        if bits == 8:
            if layer.moe_config.ep_size != 1:
                raise ValueError("AWQ W8A16 expert loading requires EP size 1")
            # Native AWQ loading assumes nibbles even when the compute path
            # falls back to vLLM. Keep the byte loader in both cases.
            method = FLAWQW8A16MoEMethod(method.quant_config, layer.moe_config)
        from .moe import should_enable_packed_wna16_moe

        if should_enable_packed_wna16_moe():
            from .moe_experts import FLPackedWNA16Experts

            experts = FLPackedWNA16Experts.select(
                layer, bits, config.group_size, awq_method=method
            )
            if experts is not None:
                return experts
        logger.info_once("Using native vLLM AWQ W%dA16 MoE compute.", bits)
        return method

    select._fl_wna16 = True
    AutoAWQConfig.get_quant_method = select
    return True
