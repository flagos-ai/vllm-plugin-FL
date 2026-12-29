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
"""FlagGems scaled-mm adapter for dynamic-token/per-channel W8A8."""

from __future__ import annotations

from functools import lru_cache

import torch

from vllm.model_executor.kernels.linear import (
    Int8ScaledMMLinearKernel,
    Int8ScaledMMLinearLayerConfig,
)
from vllm.model_executor.layers.quantization.utils import replace_parameter

from vllm_fl.dispatch import CachedOp
from vllm_fl.models.hy4.compact915 import compact915_enabled, final_enabled
from vllm_fl.utils import (
    is_oot_enabled,
    use_flaggems_op,
)

FLAGGEMS_W8A8_LINEAR_OP = "w8a8_dynamic_per_token_linear"

_dynamic_per_token_quant_int8 = CachedOp("dynamic_per_token_quant_int8")
_COMPACT915_PROJECTIONS = frozenset(
    {
        (6144, 2048),
        (2048, 2048),
        (6144, 576),
        (2048, 6144),
        (6144, 4608),
        (2304, 6144),
        (6144, 512),
        (256, 6144),
    }
)


@lru_cache(maxsize=1)
def _metax_scaled_mm():
    try:
        from flag_gems.runtime.backend._metax.ops.mm_w8a8_int8 import mm_w8a8_int8_out
    except (ImportError, OSError):
        return None
    return mm_w8a8_int8_out


class FLW8A8DynamicLinearKernel(Int8ScaledMMLinearKernel):
    """Use FlagGems scaled-mm with the vLLM dynamic-W8A8 contract.

    Runtime operands are ``A=[M,K] int8``, ``B=[K,N] int8``,
    ``scale_a=[M,1] fp32`` and ``scale_b=[N] fp32``.
    """

    @classmethod
    def is_supported(
        cls,
        compute_capability: int | None = None,
    ) -> tuple[bool, str | None]:
        del compute_capability
        if not is_oot_enabled():
            return False, "FL W8A8 kernels are disabled"
        if not use_flaggems_op(FLAGGEMS_W8A8_LINEAR_OP):
            return False, "FlagGems W8A8 linear is disabled by policy"
        if compact915_enabled() and _metax_scaled_mm() is None:
            return False, "MetaX FlagGems W8A8 provider is unavailable"
        return True, None

    @classmethod
    def can_implement(
        cls,
        config: Int8ScaledMMLinearLayerConfig,
    ) -> tuple[bool, str | None]:
        if not config.is_channelwise:
            return False, "requires per-channel weights"
        if config.is_static_input_scheme:
            return False, "requires dynamic input quantization"
        if not config.input_symmetric:
            return False, "requires symmetric INT8 activations"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w_q_name, w_s_name, i_s_name, i_zp_name, azp_adj_name = self.layer_param_names
        weight = getattr(layer, w_q_name)
        weight_scale = getattr(layer, w_s_name)
        if weight.ndim != 2 or weight.dtype != torch.int8:
            raise ValueError("FL W8A8 expects checkpoint weight as 2D int8")
        if weight_scale.numel() != weight.shape[0]:
            raise ValueError("FL W8A8 requires one scale per output channel")

        # The MetaX projection provider consumes column-major B in [K, N].
        transposed = weight.t()
        if not compact915_enabled():
            transposed = transposed.contiguous()
        replace_parameter(
            layer,
            w_q_name,
            torch.nn.Parameter(transposed, requires_grad=False),
        )
        replace_parameter(
            layer,
            w_s_name,
            torch.nn.Parameter(
                weight_scale.reshape(-1).to(torch.float32).contiguous(),
                requires_grad=False,
            ),
        )
        setattr(layer, i_s_name, None)
        setattr(layer, i_zp_name, None)
        setattr(layer, azp_adj_name, None)

    def try_swiglu_down(self, layer, gate_up):
        """Elide the intermediate BF16 tensor for the two audited down projections."""
        weight, scale, input_scale, zero, adjustment = self._get_layer_params(layer)
        width = weight.shape[0]
        if (
            gate_up.ndim != 2
            or gate_up.shape[1] != 2 * width
            or not 1 <= gate_up.shape[0] <= 2048
            or not gate_up.is_cuda
            or not gate_up.is_contiguous()
            or gate_up.dtype != torch.bfloat16
            or width not in (256, 2304)
            or weight.shape != (width, 6144)
            or weight.stride() != (1, width)
            or weight.dtype != torch.int8
            or scale.numel() != 6144
            or scale.dtype != torch.float32
            or not scale.is_contiguous()
            or weight.device != gate_up.device
            or scale.device != gate_up.device
            or any(v is not None for v in (input_scale, zero, adjustment))
            or _metax_scaled_mm() is None
        ):
            return None
        from vllm_fl.models.hy4.c550.quant import fuse

        codes, factors = fuse(gate_up)
        out = gate_up.new_empty((gate_up.shape[0], 6144))
        _metax_scaled_mm()(codes, weight, factors, scale.reshape(-1, 1), out=out)
        return out

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight, weight_scale, _, _, _ = self._get_layer_params(layer)
        original_shape = x.shape
        x_2d = x.reshape(-1, original_shape[-1]).contiguous()
        if (
            final_enabled()
            and x_2d.is_cuda
            and x_2d.dtype == torch.bfloat16
            and 0 < x_2d.shape[1] <= 16384
        ):
            from vllm_fl.models.hy4.c550.quant import dynamic

            x_q, x_scale = dynamic(x_2d)
        else:
            x_q, x_scale = _dynamic_per_token_quant_int8(x_2d)
        if compact915_enabled():
            from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
                triton_scaled_mm,
            )

            scales = weight_scale.reshape(-1, 1)
            m, k = x_q.shape
            n = weight.shape[1]
            if (
                bias is None
                and x.dtype == torch.bfloat16
                and 1 <= m <= 2048
                and (k, n) in _COMPACT915_PROJECTIONS
                and x_q.is_contiguous()
                and weight.stride() == (1, k)
                and x_scale.dtype == torch.float32
                and x_scale.shape == (m, 1)
                and x_scale.is_contiguous()
            ):
                output = x.new_empty((m, n))
                _metax_scaled_mm()(x_q, weight, x_scale, scales, out=output)
            else:
                output = triton_scaled_mm(
                    x_q,
                    weight,
                    x_scale,
                    scales,
                    out_dtype=x.dtype,
                    bias=bias,
                )
        else:
            from flag_gems import scaled_mm

            output = scaled_mm(
                x_q,
                weight,
                x_scale,
                weight_scale,
                bias=bias,
                out_dtype=x.dtype,
            )
        return output.reshape(*original_shape[:-1], weight.shape[1])


def register_fl_w8a8_linear_kernel(registry: dict) -> bool:
    """Prepend FlagGems while retaining native INT8 kernels as fallback."""
    from vllm.platforms import PlatformEnum

    # PlatformFL always selects through the OOT registry. On NVIDIA that list
    # has already inherited CUDA's native Cutlass/Triton candidates, so
    # prepending here keeps them available as ordered fallbacks.
    candidates = registry.setdefault(PlatformEnum.OOT, [])
    if FLW8A8DynamicLinearKernel not in candidates:
        candidates.insert(0, FLW8A8DynamicLinearKernel)
    return True


__all__ = [
    "FLAGGEMS_W8A8_LINEAR_OP",
    "FLW8A8DynamicLinearKernel",
    "register_fl_w8a8_linear_kernel",
]
