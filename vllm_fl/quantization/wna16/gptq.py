"""OOT linear methods for GPTQ group-128 weights."""

from dataclasses import replace
from functools import wraps

import torch

from vllm.config.vllm import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
    MPLinearKernel,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQConfig
from vllm.model_executor.layers.quantization.utils.gptq_utils import (
    get_dynamic_override,
)
from vllm.platforms import PlatformEnum, current_platform
from vllm.scalar_type import scalar_types
from vllm.triton_utils import tl, triton

from .kernel.w4a16_gemm import fl_triton_w4a16_gemm
from .linear import FLWNA16LinearKernel
from .packed_experts import PackedWNA16ActOrderExperts, PackedWNA16Experts
from vllm_fl.utils import is_oot_enabled, use_flaggems_op


def _supports_gptq_linear():
    return (
        is_oot_enabled()
        and use_flaggems_op("wna16_linear")
        and (current_platform.is_cuda() or current_platform.is_rocm())
        and torch.cuda.is_available()
    )


class _SortedGroupKernel(FLWNA16LinearKernel):
    def process_weights_after_loading(self, layer):
        _, _, zeros, groups = self._get_weight_params(layer)
        # AutoGPTQ stores zero minus one in each nibble. uint4b8 uses zero=8.
        if not torch.all(zeros == 0x77777777):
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

    def apply_weights(self, layer, x, bias=None):
        return super().apply_weights(
            layer, x.index_select(-1, layer.gptq_input_order), bias
        )


class FLGPTQInt4ActOrderKernel(_SortedGroupKernel):
    @classmethod
    def can_implement(cls, config):
        context = get_current_vllm_config_or_none()
        if not isinstance(getattr(context, "quant_config", None), AutoGPTQConfig):
            return False, "requires AutoGPTQ parameters"
        if (
            not config.has_g_idx
            or config.weight_type != scalar_types.uint4b8
            or config.group_size != 128
            or not _supports_gptq_linear()
        ):
            return False, "requires symmetric GPTQ with act-order and groups of 128"
        return FLWNA16LinearKernel.can_implement(replace(config, has_g_idx=False))

    def process_weights_after_loading(self, layer):
        if self.config.partition_weight_shape[0] == self.config.full_weight_shape[0]:
            return super().process_weights_after_loading(layer)

        _, scales, zeros, groups = self._get_weight_params(layer)
        num_groups = self.config.full_weight_shape[0] // self.config.group_size
        if scales.shape[0] != num_groups or not torch.all(zeros == 0x77777777):
            raise ValueError(
                "Expected replicated GPTQ scales and symmetric zero points"
            )
        ids = groups.cpu().long()
        if ids.min() < 0 or ids.max() >= num_groups:
            raise ValueError("Invalid GPTQ group index in input shard")
        counts = ids.bincount(minlength=num_groups)
        if counts.max() > self.config.group_size:
            raise ValueError("Too many local channels in a GPTQ group")

        # Only local channels contribute to the rank's partial product. Pad each
        # scale group to GEMM tiles of 32 and encode padding weights as zero.
        tiles = (counts + 31) // 32
        ends = (tiles * 32).cumsum(0)
        starts = ends - tiles * 32
        offsets = counts.cumsum(0) - counts
        sorted_ids, order = ids.sort(stable=True)
        slots = starts[sorted_ids] + torch.arange(len(ids)) - offsets[sorted_ids]
        gather = torch.zeros(int(ends[-1]), dtype=torch.long)
        gather[slots] = order
        self.w_zp_name = None
        FLWNA16LinearKernel.process_weights_after_loading(self, layer)
        packed, scales, _, _ = self._get_weight_params(layer)
        device = packed.device
        padded = packed.new_full(
            (len(gather), packed.shape[1]), -2004318072
        )  # 0x88888888
        padded.index_copy_(
            0, slots.to(device), packed.index_select(0, order.to(device))
        )
        packed.data = padded
        scales.data = scales.repeat_interleave(tiles.to(device), dim=0)
        layer.register_buffer("gptq_input_order", gather.to(device), persistent=False)

    def apply_weights(self, layer, x, bias=None):
        if self.config.partition_weight_shape[0] == self.config.full_weight_shape[0]:
            return super().apply_weights(layer, x, bias)
        packed, scales, _, _ = self._get_weight_params(layer)
        a = x.index_select(-1, layer.gptq_input_order)
        y = fl_triton_w4a16_gemm(a.reshape(-1, a.shape[-1]), packed, scales, None, 32)
        y = y.reshape(*x.shape[:-1], y.shape[-1])
        return y if bias is None else y + bias


@triton.jit
def _gptq_int8_gemm(
    x,
    words,
    scales,
    groups,
    out,
    m,
    n: tl.constexpr,
    k: tl.constexpr,
    stride_m,
    stride_k,
    ordered: tl.constexpr,
    bm: tl.constexpr,
    bn: tl.constexpr,
    bk: tl.constexpr,
):
    rows = tl.program_id(0) * bm + tl.arange(0, bm)
    cols = tl.program_id(1) * bn + tl.arange(0, bn)
    acc = tl.full((bm, bn), 0, tl.float32)
    for tile in range(k // bk):
        channels = tile * bk + tl.arange(0, bk)
        a = tl.load(
            x + rows[:, None] * stride_m + channels[None, :] * stride_k,
            rows[:, None] < m,
            other=0,
        )
        packed = tl.load(
            words + (channels[:, None] // 4) * n + cols[None, :],
            cols[None, :] < n,
            other=0,
        )
        codes = ((packed >> (8 * (channels[:, None] % 4))) & 255) - 128
        if ordered:
            group = tl.load(groups + channels)
            scale = tl.load(
                scales + group[:, None] * n + cols[None, :], cols[None, :] < n, other=0
            )
        else:
            scale = tl.load(scales + (tile * bk // 128) * n + cols, cols < n, other=0)[
                None, :
            ]
        weight = (codes.to(tl.float32) * scale).to(a.dtype)
        acc += tl.dot(a, weight)
    tl.store(
        out + rows[:, None] * n + cols[None, :],
        acc,
        (rows[:, None] < m) & (cols[None, :] < n),
    )


class FLGPTQInt8Kernel(MPLinearKernel):
    """Consume GPTQ K-packed bytes and rank-local channels in checkpoint order."""

    @classmethod
    def get_min_capability(cls):
        return 0

    @classmethod
    def can_implement(cls, config):
        if (
            config.weight_type != scalar_types.uint8b128
            or config.zero_points
            or config.group_size != 128
            or config.partition_weight_shape[0] % 128
            or config.partition_weight_shape[1] % 4
            or config.act_type not in (torch.bfloat16, torch.float16)
            or config.out_type not in (None, config.act_type)
            or not _supports_gptq_linear()
        ):
            return False, "requires symmetric group-128 GPTQ INT8 on a supported device"
        context = get_current_vllm_config_or_none()
        quant = context.quant_config if context is not None else None
        if (
            not isinstance(quant, AutoGPTQConfig)
            or quant.full_config.get("checkpoint_format") != "gptq"
        ):
            return False, "requires AutoGPTQ v1 packed weights"
        return True, None

    def process_weights_after_loading(self, layer):
        words, scales, zeros, groups = self._get_weight_params(layer)
        k, n = self.config.partition_weight_shape
        full_k = self.config.full_weight_shape[0]
        count = (full_k if self.config.has_g_idx else k) // 128
        if (
            words.shape != (k // 4, n)
            or words.dtype != torch.int32
            or scales.shape != (count, n)
            or scales.dtype != self.config.act_type
            or not words.is_contiguous()
            or not scales.is_contiguous()
            or zeros.shape != (count, n // 4)
            or not torch.all(zeros == 0x7F7F7F7F)
            or groups.shape != (k,)
            or groups.dtype != torch.int32
        ):
            raise ValueError("Expected symmetric K-packed INT8 GPTQ v1 weights")
        if self.config.has_g_idx:
            counts = groups.cpu().long()
            if (
                counts.min() < 0
                or counts.max() >= count
                or counts.bincount(minlength=count).max() > 128
            ):
                raise ValueError("Invalid GPTQ group indices for replicated scales")
        else:
            expected = torch.arange(k, device=groups.device) // 128
            if not torch.equal(groups - groups[0], expected):
                raise ValueError("Expected contiguous GPTQ groups for local scales")

    def apply_weights(self, layer, x, bias=None):
        words, scales, _, groups = self._get_weight_params(layer)
        k, n = self.config.partition_weight_shape
        a = x.reshape(-1, k)
        out = x.new_empty((a.shape[0], n))
        if a.shape[0]:
            _gptq_int8_gemm[(triton.cdiv(a.shape[0], 16), triton.cdiv(n, 64))](
                a,
                words,
                scales,
                groups,
                out,
                a.shape[0],
                n,
                k,
                *a.stride(),
                self.config.has_g_idx,
                16,
                64,
                32,
            )
        result = out.view(*x.shape[:-1], n)
        return result if bias is None else result + bias


logger = init_logger(__name__)


def _install_gptq_moe_selector() -> None:
    """Select a supported packed GPTQ expert method at model construction."""
    original = AutoGPTQConfig.get_quant_method
    if getattr(original, "_fl_wna16", False):
        return

    @wraps(original)
    def select(config, layer, prefix):
        if not isinstance(layer, RoutedExperts):
            return original(config, layer, prefix)

        canonical_gptq = (
            config.weight_bits in (4, 8)
            and (
                config.weight_bits == 4
                or config.full_config.get("checkpoint_format") == "gptq"
            )
            and config.is_sym
            and config.group_size == 128
            and get_dynamic_override(config, prefix) is None
        )
        use_fl = (
            canonical_gptq
            and current_platform.is_out_of_tree()
            and is_oot_enabled()
            and use_flaggems_op("wna16_moe")
        )
        if use_fl:
            experts_cls = (
                PackedWNA16ActOrderExperts if config.desc_act else PackedWNA16Experts
            )
            experts = experts_cls.select(layer, config.weight_bits)
            if experts is not None:
                logger.info_once(
                    "Using %s for GPTQ INT%d MoE.",
                    experts_cls.__name__,
                    config.weight_bits,
                )
                return experts
        return original(config, layer, prefix)

    select._fl_wna16 = True
    AutoGPTQConfig.get_quant_method = select


def register_gptq_formats(registry):
    candidates = registry.setdefault(PlatformEnum.OOT, [])
    for kernel in (FLGPTQInt4ActOrderKernel, FLGPTQInt8Kernel):
        if kernel not in candidates:
            candidates.insert(0, kernel)
    _install_gptq_moe_selector()
