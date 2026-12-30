# Copyright (c) 2026 BAAI. All rights reserved.

"""WNA16 linear adapter for packed groupwise INT4 and INT8 weights."""

from __future__ import annotations

from dataclasses import replace

import torch

from vllm.model_executor.kernels.linear import MPLinearKernel, MPLinearLayerConfig
from vllm.model_executor.layers.quantization.auto_awq import AutoAWQLinearMethod
from vllm.model_executor.parameter import BasevLLMParameter, permute_param_layout_
from vllm.scalar_type import scalar_types

from .kernel.w4a16_gemm import fl_triton_w4a16_gemm
from .kernel.w8a16_gemm import gptq_w8a16_gemm
from .packed import (
    GPTQ_ZERO_WORD,
    PACKED_WNA16_SUPPORTED_GROUP_SIZES,
    is_gptq_linear,
    supports_wna16_platform,
)
from .reference import awq_w8a16_linear_reference
from .repack import repack_uint4_kpacked_to_npacked
from vllm_fl.utils import is_oot_enabled, use_flaggems_op

_AWQ_INT4_UNPACK_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)
_PACKED_INT4_ZERO = -2004318072  # 0x88888888 as signed int32
_ACT_ORDER_TILE = 32
TRITON_W4A16_SUPPORTED_GROUP_SIZES = (-1, 32, 64, 128, 256)


class FLWNA16LinearKernel(MPLinearKernel):
    """Packed W4A16 dense linear adapter for CUDA-shaped OOT devices."""

    SUPPORTED_QUANT_TYPES = (scalar_types.uint4b8, scalar_types.uint4)

    @classmethod
    def get_min_capability(cls) -> int:
        return -1

    @classmethod
    def can_implement(cls, config: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if not is_oot_enabled():
            return False, "FL W4A16 linear is disabled"
        if not use_flaggems_op("wna16_linear"):
            return False, "FlagGems W4A16 linear is disabled by policy"
        if config.weight_type not in cls.SUPPORTED_QUANT_TYPES:
            return (
                False,
                f"Quant type {config.weight_type} is unsupported; "
                f"supported: {cls.SUPPORTED_QUANT_TYPES}",
            )

        if config.zero_points != (config.weight_type == scalar_types.uint4):
            return False, "FLWNA16 requires explicit zero points only for uint4"

        if config.act_type not in (torch.float16, torch.bfloat16):
            return False, "FLWNA16 requires FP16 or BF16 activations"

        if config.has_g_idx:
            return False, "FLWNA16 does not support activation ordering"

        input_size, output_size = config.partition_weight_shape

        if input_size % 8 != 0:
            return False, f"Input size {input_size} must be divisible by 8"

        if output_size % 8 != 0:
            return False, f"Output size {output_size} must be divisible by 8"

        group_size = config.group_size
        full_input_size = config.full_weight_shape[0]

        if (
            group_size != -1
            and group_size not in TRITON_W4A16_SUPPORTED_GROUP_SIZES
            and group_size != full_input_size
        ):
            return (
                False,
                f"Group size {group_size} is unsupported; "
                f"supported: {TRITON_W4A16_SUPPORTED_GROUP_SIZES} "
                f"or full K ({full_input_size})",
            )

        effective_group_size = input_size if group_size == -1 else group_size

        if effective_group_size <= 0:
            return False, f"Invalid group size {effective_group_size}"

        if input_size % effective_group_size != 0:
            return (
                False,
                f"Input size {input_size} is not divisible by group size {effective_group_size}",
            )

        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        def transform_weight(parameter: BasevLLMParameter) -> BasevLLMParameter:
            # Restore canonical checkpoint layout [N, K // 8].
            permute_param_layout_(parameter, input_dim=1, output_dim=0, packed_dim=1)

            parameter.data = repack_uint4_kpacked_to_npacked(parameter.data)
            return parameter

        def transform_scale(parameter: BasevLLMParameter) -> BasevLLMParameter:
            permute_param_layout_(parameter, input_dim=0, output_dim=1)
            parameter.data = parameter.data.contiguous()
            return parameter

        def transform_zero_point(parameter: BasevLLMParameter) -> BasevLLMParameter:
            # Both checkpoint layouts pack N. Equal axis sizes cannot identify N.
            output_dim = getattr(parameter, "output_dim", None)
            if (
                parameter.ndim != 2
                or parameter.dtype != torch.int32
                or output_dim not in (0, 1)
                or getattr(parameter, "input_dim", None) not in (None, 1 - output_dim)
                or getattr(parameter, "packed_dim", None) != output_dim
                or getattr(parameter, "packed_factor", None) != 8
            ):
                raise ValueError(
                    "Expected 2D int32 zero points packed 8 per output word"
                )

            permute_param_layout_(parameter, input_dim=0, output_dim=1, packed_dim=1)
            k, n = self.config.partition_weight_shape
            groups = 1 if self.config.group_size == -1 else k // self.config.group_size
            if parameter.shape != (groups, n // 8):
                raise ValueError(
                    f"Expected zero points of shape {(groups, n // 8)}, got {parameter.shape}"
                )
            parameter.data = parameter.data.contiguous()
            return parameter

        if self.config.zero_points:
            if self.w_zp_name is None or getattr(layer, self.w_zp_name, None) is None:
                raise ValueError("Asymmetric W4A16 requires packed zero points")
            self._transform_param(layer, self.w_zp_name, transform_zero_point)
        elif self.w_zp_name is not None:
            # Symmetric GPTQ checkpoints can still register a qzeros placeholder.
            layer.register_parameter(self.w_zp_name, None)

        self._transform_param(layer, self.w_q_name, transform_weight)
        self._transform_param(layer, self.w_s_name, transform_scale)

    def apply_weights(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        config = self.config
        weight, scale, zero_point, _ = self._get_weight_params(layer)
        input_size, output_size = config.partition_weight_shape
        group_size = input_size if config.group_size == -1 else config.group_size
        zp_bias = config.weight_type.bias if config.weight_type.has_bias() else 0
        inputs = x.reshape(-1, x.shape[-1]).contiguous()
        output = fl_triton_w4a16_gemm(
            inputs, weight, scale, zero_point, group_size, zp_bias
        )
        if bias is not None:
            output.add_(bias)
        return output.reshape(*x.shape[:-1], output_size)


class _SortedGroupKernel(FLWNA16LinearKernel):
    """Restore contiguous K groups and apply the same input permutation."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        _, _, zeros, groups = self._get_weight_params(layer)
        # AutoGPTQ stores zero minus one in each nibble. uint4b8 uses zero=8.
        if not torch.all(zeros == GPTQ_ZERO_WORD[4]):
            raise ValueError("Noncanonical GPTQ zero points")
        order = torch.argsort(groups, stable=True)
        expected = (
            torch.arange(len(order), device=order.device) // self.config.group_size
        )
        if not torch.equal(groups[order], expected):
            raise ValueError("Incomplete activation-order scale groups")
        layer.register_buffer("gptq_input_order", order, persistent=False)
        self.w_zp_name = None
        super().process_weights_after_loading(layer)
        packed = getattr(layer, self.w_q_name)
        packed.data = packed.data.index_select(0, order)

    def apply_weights(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        return super().apply_weights(
            layer, x.index_select(-1, layer.gptq_input_order), bias
        )


class FLGPTQW4A16ActOrderLinearKernel(_SortedGroupKernel):
    """Use replicated scales when a TP shard contains partial GPTQ groups."""

    @classmethod
    def can_implement(cls, config: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if (
            not config.has_g_idx
            or config.weight_type != scalar_types.uint4b8
            or config.group_size not in PACKED_WNA16_SUPPORTED_GROUP_SIZES
            or not is_gptq_linear(4)
        ):
            return False, (
                "requires symmetric GPTQ with act-order and a group size in "
                f"{PACKED_WNA16_SUPPORTED_GROUP_SIZES}"
            )
        return FLWNA16LinearKernel.can_implement(replace(config, has_g_idx=False))

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.config.partition_weight_shape[0] == self.config.full_weight_shape[0]:
            return super().process_weights_after_loading(layer)

        _, scales, zeros, groups = self._get_weight_params(layer)
        num_groups = self.config.full_weight_shape[0] // self.config.group_size
        if scales.shape[0] != num_groups or not torch.all(zeros == GPTQ_ZERO_WORD[4]):
            raise ValueError(
                "Expected replicated GPTQ scales and symmetric zero points"
            )
        group_ids = groups.cpu().long()
        if group_ids.min() < 0 or group_ids.max() >= num_groups:
            raise ValueError("Invalid GPTQ group index in input shard")
        counts = group_ids.bincount(minlength=num_groups)
        if counts.max() > self.config.group_size:
            raise ValueError("Too many local channels in a GPTQ group")

        # Only local channels contribute to the rank's partial product. Pad each
        # scale group to GEMM tiles of 32 and encode padding weights as zero.
        tiles = (counts + _ACT_ORDER_TILE - 1) // _ACT_ORDER_TILE
        ends = (tiles * _ACT_ORDER_TILE).cumsum(0)
        starts = ends - tiles * _ACT_ORDER_TILE
        offsets = counts.cumsum(0) - counts
        sorted_ids, order = group_ids.sort(stable=True)
        slots = starts[sorted_ids] + torch.arange(len(group_ids)) - offsets[sorted_ids]
        gather = torch.zeros(int(ends[-1]), dtype=torch.long)
        gather[slots] = order
        self.w_zp_name = None
        FLWNA16LinearKernel.process_weights_after_loading(self, layer)
        packed, scales, _, _ = self._get_weight_params(layer)
        device = packed.device
        padded = packed.new_full((len(gather), packed.shape[1]), _PACKED_INT4_ZERO)
        padded.index_copy_(
            0, slots.to(device), packed.index_select(0, order.to(device))
        )
        packed.data = padded
        scales.data = scales.repeat_interleave(tiles.to(device), dim=0)
        layer.register_buffer("gptq_input_order", gather.to(device), persistent=False)

    def apply_weights(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.config.partition_weight_shape[0] == self.config.full_weight_shape[0]:
            return super().apply_weights(layer, x, bias)
        packed, scales, _, _ = self._get_weight_params(layer)
        inputs = x.index_select(-1, layer.gptq_input_order)
        output = fl_triton_w4a16_gemm(
            inputs.reshape(-1, inputs.shape[-1]), packed, scales, None, _ACT_ORDER_TILE
        )
        output = output.reshape(*x.shape[:-1], output.shape[-1])
        return output if bias is None else output + bias


class FLGPTQW8A16LinearKernel(MPLinearKernel):
    """Consume GPTQ K-packed bytes and rank-local channels in checkpoint order."""

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def can_implement(cls, config: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if (
            config.weight_type != scalar_types.uint8b128
            or config.zero_points
            or config.group_size not in PACKED_WNA16_SUPPORTED_GROUP_SIZES
            or config.partition_weight_shape[0] % config.group_size
            or config.partition_weight_shape[1] % 4
            or config.act_type not in (torch.bfloat16, torch.float16)
            or config.out_type not in (None, config.act_type)
            or not is_oot_enabled()
            or not use_flaggems_op("wna16_linear")
        ):
            return False, (
                "requires symmetric GPTQ INT8 on a supported device with a group "
                f"size in {PACKED_WNA16_SUPPORTED_GROUP_SIZES}"
            )
        if not is_gptq_linear(8):
            return False, "requires AutoGPTQ v1 packed weights"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        qweight, scales, zeros, groups = self._get_weight_params(layer)
        k, n = self.config.partition_weight_shape
        full_k = self.config.full_weight_shape[0]
        num_groups = (full_k if self.config.has_g_idx else k) // self.config.group_size
        if (
            qweight.shape != (k // 4, n)
            or qweight.dtype != torch.int32
            or scales.shape != (num_groups, n)
            or scales.dtype != self.config.act_type
            or not qweight.is_contiguous()
            or not scales.is_contiguous()
            or zeros.shape != (num_groups, n // 4)
            or not torch.all(zeros == GPTQ_ZERO_WORD[8])
            or groups.shape != (k,)
            or groups.dtype != torch.int32
        ):
            raise ValueError("Expected symmetric K-packed INT8 GPTQ v1 weights")
        if self.config.has_g_idx:
            group_ids = groups.cpu().long()
            if (
                group_ids.min() < 0
                or group_ids.max() >= num_groups
                or group_ids.bincount(minlength=num_groups).max()
                > self.config.group_size
            ):
                raise ValueError("Invalid GPTQ group indices for replicated scales")
        else:
            expected = torch.arange(k, device=groups.device) // self.config.group_size
            if not torch.equal(groups - groups[0], expected):
                raise ValueError("Expected contiguous GPTQ groups for local scales")

    def apply_weights(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        qweight, scales, _, groups = self._get_weight_params(layer)
        k, n = self.config.partition_weight_shape
        inputs = x.reshape(-1, k)
        output = x.new_empty((inputs.shape[0], n))
        if inputs.shape[0]:
            gptq_w8a16_gemm(
                inputs,
                qweight,
                scales,
                groups,
                output,
                group_size=self.config.group_size,
                ordered=self.config.has_g_idx,
            )
        result = output.view(*x.shape[:-1], n)
        return result if bias is None else result + bias


class FLAWQW4A16LinearMethod(AutoAWQLinearMethod):
    """Reorder AWQ output nibbles once after loading each TP shard."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        for name in ("qweight", "qzeros"):
            words = getattr(layer, name)
            packed = torch.zeros_like(words)
            for target, source in enumerate(_AWQ_INT4_UNPACK_ORDER):
                packed.bitwise_or_(((words >> (4 * source)) & 15) << (4 * target))
            setattr(
                layer,
                name,
                torch.nn.Parameter(packed.contiguous(), requires_grad=False),
            )

    def apply(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        inputs = x.reshape(-1, x.shape[-1]).contiguous()
        output = fl_triton_w4a16_gemm(
            inputs,
            layer.qweight,
            layer.scales,
            layer.qzeros,
            self.quant_config.group_size,
        )
        output = output.reshape(*x.shape[:-1], output.shape[-1])
        return output if bias is None else output + bias


class FLAWQW8A16LinearMethod(AutoAWQLinearMethod):
    """Execute FlagOS-Compressor's AWQ W8A16 layout."""

    def apply(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        return awq_w8a16_linear_reference(
            x,
            layer.qweight,
            layer.scales,
            layer.qzeros,
            self.quant_config.group_size,
            bias,
        )


def register_fl_wna16_linear_kernel(registry: dict) -> bool:
    """
    Register the portable Triton WNA16 adapter for CUDA-shaped OOT devices.
    """
    from vllm.platforms import PlatformEnum

    if not supports_wna16_platform():
        return False

    candidates = registry.setdefault(PlatformEnum.OOT, [])

    for kernel in (
        FLWNA16LinearKernel,
        FLGPTQW4A16ActOrderLinearKernel,
        FLGPTQW8A16LinearKernel,
    ):
        if kernel not in candidates:
            candidates.insert(0, kernel)

    return True


__all__ = [
    "FLWNA16LinearKernel",
    "FLGPTQW4A16ActOrderLinearKernel",
    "FLGPTQW8A16LinearKernel",
    "FLAWQW4A16LinearMethod",
    "FLAWQW8A16LinearMethod",
    "register_fl_wna16_linear_kernel",
]
