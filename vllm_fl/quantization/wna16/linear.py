# Copyright (c) 2026 BAAI. All rights reserved.

"""WNA16 linear adapter for packed groupwise INT4 weights."""

from __future__ import annotations

import torch

from vllm.model_executor.kernels.linear import MPLinearKernel, MPLinearLayerConfig
from vllm.model_executor.parameter import BasevLLMParameter, permute_param_layout_
from vllm.scalar_type import scalar_types

from .kernel.w4a16_gemm import fl_triton_w4a16_gemm
from .repack import repack_uint4_kpacked_to_npacked
from vllm_fl.utils import is_oot_enabled, use_flaggems_op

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


def register_fl_wna16_linear_kernel(registry: dict) -> bool:
    """
    Register the portable Triton WNA16 adapter for CUDA-shaped OOT devices.
    """
    from vllm.platforms import PlatformEnum, current_platform

    if current_platform._enum != PlatformEnum.OOT:
        return False

    if getattr(current_platform, "device_type", None) != "cuda":
        return False

    candidates = registry.setdefault(PlatformEnum.OOT, [])

    if FLWNA16LinearKernel not in candidates:
        candidates.insert(0, FLWNA16LinearKernel)

    return True


__all__ = [
    "FLWNA16LinearKernel",
    "register_fl_wna16_linear_kernel",
]
