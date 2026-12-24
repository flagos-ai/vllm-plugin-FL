# Copyright (c) 2026 BAAI. All rights reserved.
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""T-Head PPU FP8 linear adapters.

PPU has no native FP8 matrix-multiply support: ``torch._scaled_mm`` rejects
compute capability 8.0 and the FlagGems Triton ``scaled_mm`` fallback converts
operands to FP16 per tile, which measured 10-20x slower than the vendor BF16
GEMM. This module provides, for the T-Head backend only:

* ``FLFp8DequantBf16LinearKernel``: dequantizes a per-tensor FP8 weight to BF16
  once after loading and runs the native BF16 matmul (issue #807); and
* pure-torch implementations of the ``_C`` FP8 quantization ops that the vLLM
  ``empty`` wheel defines as schemas only. ``Fp8LinearMethod`` calls them while
  requantizing per-tensor weights during loading (``requantize_with_max_scale``)
  and when quantizing activations, so they are required even though the linear
  kernel itself is BF16 based.

Removal condition: drop the quant-op fallbacks once the PPU build ships
``vllm._C`` FP8 quantization kernels, and drop the dequant kernel once PPU has
a performant native FP8 GEMM backend.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear import (
    FP8ScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
)
from vllm.model_executor.layers.quantization.utils import replace_parameter

logger = init_logger(__name__)

_FP8_QUANT_OP_NAMES = (
    "static_scaled_fp8_quant",
    "dynamic_scaled_fp8_quant",
    "dynamic_per_token_scaled_fp8_quant",
)

# Keeps the torch.library registrations alive for the process lifetime.
_STATE: dict = {"lib": None}


def _platform_vendor() -> str | None:
    """Resolve the active vendor without constructing the FL platform early."""
    try:
        from vllm.platforms import current_platform

        vendor = getattr(current_platform, "vendor_name", None)
        if vendor:
            return vendor
    except Exception:
        # Platform lookup is optional; fall back to the plugin device probe.
        pass
    try:
        from vllm_fl.utils import DeviceInfo

        return DeviceInfo().vendor_name
    except Exception:
        return None


@lru_cache(maxsize=1)
def _fp8_constants() -> tuple[float, float, float]:
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        get_fp8_min_max,
    )

    fp8_min, fp8_max = get_fp8_min_max()
    # Matches vLLM's QuantFP8 native path for the minimum dynamic scale.
    return fp8_min, fp8_max, 1.0 / (fp8_max * 512.0)


def _static_scaled_fp8_quant(result, input, scale, group_shape=None):
    """Pure-torch implementation of ``_C::static_scaled_fp8_quant``."""
    fp8_min, fp8_max, _ = _fp8_constants()
    x = input
    scale_f32 = scale.to(torch.float32)
    if group_shape is None:
        factor = scale_f32.reciprocal()
    else:
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            GroupShape,
            group_broadcast,
            prep_scale_for_group_broadcast,
        )

        if not isinstance(group_shape, GroupShape):
            group_shape = GroupShape(*group_shape)
        prepared = prep_scale_for_group_broadcast(scale_f32, x, group_shape)
        factor = group_broadcast(prepared, x.shape[-2:]).reciprocal()
    quantized = (
        (x.to(torch.float32) * factor).clamp(fp8_min, fp8_max).to(result.dtype)
    )
    result[: quantized.shape[0]].copy_(quantized)


def _dynamic_scaled_fp8_quant(result, input, scale):
    """Pure-torch implementation of ``_C::dynamic_scaled_fp8_quant``."""
    fp8_min, fp8_max, min_scale = _fp8_constants()
    x = input
    x_max = x.abs().max().unsqueeze(-1).to(torch.float32)
    s = (x_max / fp8_max).clamp(min=min_scale)
    scale.copy_(s.reshape(scale.shape))
    quantized = (x.to(torch.float32) / s).clamp(fp8_min, fp8_max).to(result.dtype)
    result[: quantized.shape[0]].copy_(quantized)


def _dynamic_per_token_scaled_fp8_quant(result, input, scale, scale_ub=None):
    """Pure-torch implementation of ``_C::dynamic_per_token_scaled_fp8_quant``."""
    fp8_min, fp8_max, min_scale = _fp8_constants()
    x = input
    rows = x.shape[0]
    x_max = x.abs().amax(dim=-1, keepdim=True).to(torch.float32)
    if scale_ub is not None:
        x_max = x_max.clamp(max=scale_ub)
    s = (x_max / fp8_max).clamp(min=min_scale)
    scale[:rows].copy_(s.reshape(scale[:rows].shape))
    quantized = (x.to(torch.float32) / s).clamp(fp8_min, fp8_max).to(result.dtype)
    result[:rows].copy_(quantized)


def _quant_ops_namespace():
    return getattr(torch.ops, "_C", None)


def _has_registered_impl(name: str) -> bool:
    qualified = f"_C::{name}"
    try:
        if torch._C._dispatch_has_kernel_for_any_dispatch_key(
            qualified, torch._C._dispatch_keyset_full()
        ):
            return True
    except Exception:
        # Bulk dispatch query is unavailable on some torch builds; use the
        # per-dispatch-key probe below instead.
        pass
    for key in (
        "CompositeImplicitAutograd",
        "CompositeExplicitAutograd",
        "CUDA",
        "CPU",
    ):
        try:
            if torch._C._dispatch_has_kernel_for_dispatch_key(qualified, key):
                return True
        except Exception:
            continue
    return False


def install_thead_fp8_quant_ops() -> bool:
    """Register FP8 quantization ops missing from the T-Head empty wheel.

    Only ops that currently have no registered implementation are filled, so a
    future wheel shipping native kernels keeps ownership automatically.
    Returns ``True`` when at least one fallback was installed.
    """
    if _STATE["lib"] is not None:
        return False

    from vllm_fl.ops._C_ops_registry import register_op_schemas

    register_op_schemas()

    ops = _quant_ops_namespace()
    if ops is None:
        logger.warning(
            "[vllm_fl] torch.ops._C unavailable; FP8 quantization fallbacks skipped"
        )
        return False

    impls = {
        "static_scaled_fp8_quant": _static_scaled_fp8_quant,
        "dynamic_scaled_fp8_quant": _dynamic_scaled_fp8_quant,
        "dynamic_per_token_scaled_fp8_quant": _dynamic_per_token_scaled_fp8_quant,
    }
    lib = torch.library.Library("_C", "FRAGMENT")
    registered = False
    for name in _FP8_QUANT_OP_NAMES:
        if not hasattr(ops, name):
            continue
        if _has_registered_impl(name):
            continue
        lib.impl(name, impls[name], "CompositeImplicitAutograd")
        registered = True
    _STATE["lib"] = lib
    return registered


class FLFp8DequantBf16LinearKernel(FP8ScaledMMLinearKernel):
    """BF16-dequant fallback for per-tensor FP8 checkpoints on T-Head PPU."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        del compute_capability
        if _platform_vendor() != "thead":
            return False, "requires T-Head PPU"
        return True, None

    @classmethod
    def can_implement(
        cls, config: FP8ScaledMMLinearLayerConfig
    ) -> tuple[bool, str | None]:
        if not config.weight_quant_key.scale.group_shape.is_per_tensor():
            return False, "requires per-tensor weight scales"
        return True, None

    def input_quant_key(self):
        # Activations are consumed as BF16 directly; never request pre-quantized
        # FP8 activations from upstream fusion passes.
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight, weight_scale, _, _ = self._get_layer_params(layer)
        target_dtype = self.config.input_dtype or torch.bfloat16
        if weight.dtype == target_dtype:
            return
        # ``weight`` is the [K, N] view of the [N, K] checkpoint layout.
        dequant = (
            (weight.t().to(torch.float32) * weight_scale.to(torch.float32))
            .to(target_dtype)
            .contiguous()
        )
        replace_parameter(layer, "weight", dequant.t())
        replace_parameter(
            layer, "weight_scale", torch.ones_like(weight_scale.to(torch.float32))
        )
        if getattr(layer, "input_scale", None) is not None:
            layer.input_scale = None

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight, _, _, _ = self._get_layer_params(layer)
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).to(weight.dtype)
        out = torch.matmul(x_2d, weight)
        if bias is not None:
            out = out + bias
        return out.reshape(*orig_shape[:-1], weight.shape[1])

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        As: torch.Tensor,
        Bs: torch.Tensor,
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        raise NotImplementedError(
            "FLFp8DequantBf16LinearKernel computes the BF16 matmul in apply_weights"
        )


def register_fl_fp8_linear_kernel(registry: dict) -> bool:
    """Prepend the FL FP8 kernel while retaining native candidates as fallbacks."""
    from vllm.platforms import PlatformEnum

    candidates = registry.setdefault(PlatformEnum.OOT, [])
    if FLFp8DequantBf16LinearKernel not in candidates:
        candidates.insert(0, FLFp8DequantBf16LinearKernel)
    return True


def install_thead_fp8_adapters() -> bool:
    """Install T-Head FP8 linear support (quant fallbacks + dequant kernel)."""
    installed_ops = install_thead_fp8_quant_ops()
    from vllm.model_executor.kernels.linear import _POSSIBLE_FP8_KERNELS

    registered = register_fl_fp8_linear_kernel(_POSSIBLE_FP8_KERNELS)
    if registered:
        logger.info_once(
            "[vllm_fl] Installed T-Head FP8 BF16-dequant linear kernel "
            "(quant-op fallbacks installed: %s)",
            installed_ops,
        )
    return registered


__all__ = [
    "FLFp8DequantBf16LinearKernel",
    "install_thead_fp8_adapters",
    "install_thead_fp8_quant_ops",
    "register_fl_fp8_linear_kernel",
]
