# Copyright (c) 2026 BAAI. All rights reserved.

"""Hygon HCU MXFP4 MoE support (GPT-OSS checkpoints, issue #364).

vLLM 0.32's MXFP4 oracle cannot select a MoE backend on HCU:

* AITER, CUTLASS, MARLIN, FlashInfer and the OAI Triton kernels are all
  unavailable (the last also needs the ``triton_kernels`` package).
* ``EMULATION`` is rejected because its experts class requires ``amd-quark``
  and inherits ``TritonExperts``' CUDA-alike device check, while HCU is an
  out-of-tree platform with ``is_cuda_alike() == False``.

This module enables the upstream ``EMULATION`` strategy on HCU without
touching the installed vLLM package:

* select ``EMULATION`` with a Hygon experts class that dequantizes the packed
  MXFP4 weights in pure PyTorch and reuses the plugin's ``TritonExpertsFL``
  pipeline (FlagGems MoE / alignment / activation ops);
* provide pure-PyTorch replacements for vLLM's ``dequant_mxfp4`` and
  ``quant_dequant_mxfp4`` custom ops, whose upstream implementations call
  ``amd-quark``;
* register CUDA implementations for ``_C::swigluoai_and_mul`` (GPT-OSS'
  ``SWIGLUOAI`` activation) and ``_C::silu_and_mul_with_clamp``
  (``SWIGLUOAI_UNINTERLEAVE``), which the empty build leaves schema-only.

Emulation dequantizes weights on every forward, so it is a correctness
fallback, not a performance path; once Hygon ships native MXFP4 MoE kernels
(preferably through FlagGems/AITER), delete this module.

Removal condition: delete this module once vLLM selects a working native or
FlagGems MXFP4 MoE backend on HCU without requiring ``amd-quark``.
"""

from __future__ import annotations

import logging
import sys

logger = logging.getLogger(__name__)

_INSTALLED = False
_EXPERTS_CLS = None
_KEEPALIVE: list = []
_MXFP4_LUT_CACHE: dict = {}

#: E2M1 code (index) -> dequantized magnitude/sign value.
_MXFP4_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _mx_lut(torch, device):
    lut = _MXFP4_LUT_CACHE.get(device)
    if lut is None:
        lut = torch.tensor(_MXFP4_E2M1_VALUES, dtype=torch.float32, device=device)
        _MXFP4_LUT_CACHE[device] = lut
    return lut


def _dequant_mxfp4(x, scale, float_dtype):
    """Dequantize packed E2M1 values with per-32-element E8M0 block scales.

    ``x`` holds two 4-bit E2M1 codes per uint8 (low nibble first) and ``scale``
    holds one E8M0 exponent byte per 32 dequantized elements; the output has
    ``x.shape[-1] * 2`` last-dim elements in ``float_dtype``.
    """
    import torch

    if x.dtype != torch.uint8 or scale.dtype != torch.uint8:
        raise ValueError("MXFP4 dequant expects uint8 packed values and scales")
    if x.shape[:-1] != scale.shape[:-1] or x.shape[-1] != scale.shape[-1] * 16:
        raise ValueError(
            f"MXFP4 shape mismatch: values {tuple(x.shape)}, "
            f"scales {tuple(scale.shape)}"
        )

    lut = _mx_lut(torch, x.device)
    even = lut[(x & 0x0F).long()]
    odd = lut[((x >> 4) & 0x0F).long()]
    values = torch.stack((even, odd), dim=-1).reshape(*x.shape[:-1], x.shape[-1] * 2)

    scale_int = scale.to(torch.int32)
    scales = torch.exp2(scale.to(torch.float32) - 127.0)
    scales = torch.where(scale_int == 255, torch.nan, scales)
    grouped = values.reshape(*x.shape[:-1], scale.shape[-1], 32) * scales.unsqueeze(-1)
    return grouped.reshape(*x.shape[:-1], x.shape[-1] * 2).to(float_dtype)


def _quant_dequant_mxfp4(x, scale_calculation_mode="even"):
    """Emulate OCP MXFP4 activation quantize+dequantize along the last dim."""
    import torch

    del scale_calculation_mode
    if x.shape[-1] % 32 != 0:
        raise ValueError(
            f"MXFP4 activation quantization needs last dim % 32 == 0, got {x.shape[-1]}"
        )
    if x.dtype == torch.uint8:
        raise TypeError("MXFP4 activation quantization expects a floating tensor")

    original_dtype = x.dtype
    grouped = x.to(torch.float32).reshape(*x.shape[:-1], -1, 32)
    amax = grouped.abs().amax(dim=-1, keepdim=True)
    safe_amax = amax.clamp_min(2.0**-126)
    base_exp = torch.floor(torch.log2(safe_amax))
    # Match vLLM's OCP MX quantizer: bump the exponent when the block maximum
    # exceeds 1.75 * 2**floor(log2(amax)), rounding the scale up to the next
    # power of two instead of clamping values above 6 * scale.
    bump = (safe_amax >= 1.75 * torch.exp2(base_exp)).to(torch.float32)
    exponent = (base_exp + bump - 2.0).clamp(-126.0, 127.0)
    scale = torch.exp2(exponent)
    scaled = (grouped / scale).clamp(-6.0, 6.0)

    magnitude = scaled.abs()
    quantized_mag = torch.zeros_like(magnitude)
    # Midpoints between adjacent E2M1 codes. Ties round to the even code:
    # code indices 0/2/4/6 are even, so ties at 0.25/1.25/2.5/5.0 stay on the
    # lower code and ties at 0.75/1.75/3.5 move to the upper code.
    for threshold, value, tie_to_upper in (
        (0.25, 0.5, False),
        (0.75, 1.0, True),
        (1.25, 1.5, False),
        (1.75, 2.0, True),
        (2.5, 3.0, False),
        (3.5, 4.0, True),
        (5.0, 6.0, False),
    ):
        condition = magnitude >= threshold if tie_to_upper else magnitude > threshold
        quantized_mag = torch.where(
            condition,
            torch.full_like(magnitude, value),
            quantized_mag,
        )
    signed = torch.where(scaled < 0, -quantized_mag, quantized_mag) * scale
    return signed.reshape(x.shape).to(original_dtype)


def _silu_and_mul_with_clamp_impl(output, x, limit, alpha=1.0, beta=0.0):
    """Reference SwiGLU-OAI activation matching vLLM's native formula."""
    import torch

    d = x.shape[-1] // 2
    gate = torch.clamp(x[..., :d], max=limit)
    up = torch.clamp(x[..., d:], min=-limit, max=limit)
    output.copy_(gate * torch.sigmoid(alpha * gate) * (up + beta))


def _swigluoai_and_mul_impl(output, x, alpha=1.702, limit=7.0):
    """Reference interleaved GPT-OSS SwiGLU-OAI activation."""
    import torch

    gate = torch.clamp(x[..., ::2], max=limit)
    up = torch.clamp(x[..., 1::2], min=-limit, max=limit)
    output.copy_((up + 1.0) * gate * torch.sigmoid(alpha * gate))


def _has_cuda_kernel(qualified_name: str) -> bool:
    import torch

    try:
        return torch._C._dispatch_has_kernel_for_dispatch_key(qualified_name, "CUDA")
    except Exception:
        return False


def _install_cuda_ops() -> None:
    """Register CUDA kernels for ops the empty build leaves schema-only."""
    import torch

    if hasattr(torch.ops, "_C"):
        for op_name, kernel, label in (
            (
                "silu_and_mul_with_clamp",
                _silu_and_mul_with_clamp_impl,
                "SWIGLUOAI_UNINTERLEAVE",
            ),
            (
                "swigluoai_and_mul",
                _swigluoai_and_mul_impl,
                "SWIGLUOAI (GPT-OSS)",
            ),
        ):
            if not hasattr(torch.ops._C, op_name):
                continue
            if _has_cuda_kernel(f"_C::{op_name}"):
                continue
            lib = torch.library.Library("_C", "FRAGMENT")
            lib.impl(op_name, kernel, "CUDA")
            _KEEPALIVE.append(lib)
            logger.info(
                "Hygon: registered a reference CUDA kernel for _C::%s (%s)",
                op_name,
                label,
            )


def _install_mxfp4_op_overrides() -> None:
    """Replace vLLM's amd-quark-backed MXFP4 helpers with pure-PyTorch ones."""
    import vllm.model_executor.layers.fused_moe.utils as moe_utils
    import vllm.model_executor.layers.quantization.utils.mxfp4_utils as mxfp4_utils

    original_dequant = getattr(mxfp4_utils, "dequant_mxfp4", None)
    original_qdq = getattr(mxfp4_utils, "quant_dequant_mxfp4", None)

    mxfp4_utils.dequant_mxfp4 = _dequant_mxfp4
    mxfp4_utils.quant_dequant_mxfp4 = _quant_dequant_mxfp4
    moe_utils.quant_dequant_mxfp4 = _quant_dequant_mxfp4

    # Modules that imported the custom-op objects before this patch ran keep
    # their own module-global reference; rebind those exact objects only.
    for module in tuple(sys.modules.values()):
        if module is None or module in (mxfp4_utils, moe_utils):
            continue
        try:
            if (
                original_dequant is not None
                and vars(module).get("dequant_mxfp4") is original_dequant
            ):
                module.dequant_mxfp4 = _dequant_mxfp4
            if (
                original_qdq is not None
                and vars(module).get("quant_dequant_mxfp4") is original_qdq
            ):
                module.quant_dequant_mxfp4 = _quant_dequant_mxfp4
        except Exception:
            continue


def _build_experts_cls():
    """Create the Hygon MXFP4 emulation experts class (lazy vLLM imports)."""
    import torch

    from vllm.model_executor.layers.fused_moe import modular_kernel as mk

    from vllm_fl.ops.fused_moe.fused_moe_utils import TritonExpertsFL

    try:
        from vllm.model_executor.layers.fused_moe.experts.ocp_mx_emulation_moe import (
            activation_quant_dtype,
        )
    except ImportError:  # pragma: no cover - older layout
        activation_quant_dtype = None

    def _activation_dtype(scheme: str):
        if activation_quant_dtype is not None:
            return activation_quant_dtype(scheme)
        if scheme.startswith("w_mxfp4_a_mxfp4"):
            return "mxfp4"
        if scheme.startswith("w_mxfp4_a_fp8"):
            from vllm.platforms import current_platform

            return current_platform.fp8_dtype()
        if scheme.startswith("w_mxfp4"):
            return None
        raise NotImplementedError(f"Unsupported OCP MX scheme: {scheme}")

    class HygonMxfp4EmulationExperts(TritonExpertsFL):
        """Dequantize MXFP4 weights and run the plugin's BF16 MoE pipeline."""

        def __init__(self, moe_config, quant_config):
            super().__init__(moe_config, quant_config)
            scheme = quant_config.ocp_mx_scheme
            if scheme is None:
                raise ValueError("OCP MXFP4 emulation requires an OCP MX quant config")
            self.ocp_mx_scheme = scheme
            self.w1_scale_val = quant_config.w1_scale
            self.w2_scale_val = quant_config.w2_scale
            quant_config._w1.scale = None
            quant_config._w2.scale = None
            self.quantization_emulation = True
            self._quant_dtype = _activation_dtype(scheme)

        @staticmethod
        def _supports_current_device() -> bool:
            return True

        @staticmethod
        def _supports_quant_scheme(weight_key, activation_key) -> bool:
            # The oracle selects this class explicitly for emulation; the
            # checkpoint's MXFP4 keys are handled by the dequantizing apply().
            return True

        @staticmethod
        def is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        ):
            return mk.FusedMoEExperts.is_supported_config(
                cls,
                moe_config,
                weight_key,
                activation_key,
                activation_format,
            )

        @property
        def quant_dtype(self):
            return self._quant_dtype

        @property
        def expects_unquantized_inputs(self) -> bool:
            return True

        def _dequantize_weights(self, w, w_scale, dtype):
            if self.ocp_mx_scheme.startswith("w_mxfp4"):
                return _dequant_mxfp4(w, w_scale, dtype)
            raise NotImplementedError(
                f"Hygon MXFP4 emulation does not support {self.ocp_mx_scheme}"
            )

        def apply(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        ):
            assert w1.dtype == torch.uint8, "MXFP4 w1 must be packed uint8"
            assert w2.dtype == torch.uint8, "MXFP4 w2 must be packed uint8"
            w1_dequant = self._dequantize_weights(
                w1, self.w1_scale_val, hidden_states.dtype
            )
            w2_dequant = self._dequantize_weights(
                w2, self.w2_scale_val, hidden_states.dtype
            )
            a1q_scale = None
            if self._quant_dtype is not None:
                # Upstream TritonExperts.apply performs this emulated input
                # quantization for expects_unquantized_inputs kernels; the FL
                # TritonExpertsFL override expects the caller to do it.
                from vllm.model_executor.layers.fused_moe.utils import (
                    moe_kernel_quantize_input,
                )

                hidden_states, a1q_scale = moe_kernel_quantize_input(
                    hidden_states,
                    None,
                    self._quant_dtype,
                    self.per_act_token_quant,
                    self.block_shape,
                    quantization_emulation=True,
                )
            return super().apply(
                output=output,
                hidden_states=hidden_states,
                w1=w1_dequant,
                w2=w2_dequant,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=activation,
                global_num_experts=global_num_experts,
                expert_map=expert_map,
                a1q_scale=a1q_scale,
                a2_scale=a2_scale,
                workspace13=workspace13,
                workspace2=workspace2,
                expert_tokens_meta=expert_tokens_meta,
                apply_router_weight_on_input=apply_router_weight_on_input,
            )

    return HygonMxfp4EmulationExperts


def _patch_backend_selection(oracle, quant, experts_cls) -> None:
    original = oracle.select_mxfp4_moe_backend
    if getattr(original, "_vllm_fl_hygon_mxfp4", False):
        return

    def select_mxfp4_moe_backend_fl(config, activation_key=None):
        runner_backend = getattr(config, "moe_backend", "auto")
        if runner_backend in ("auto", "emulation"):
            activation_format = (
                oracle.mk.FusedMoEActivationFormat.BatchedExperts
                if config.moe_parallel_config.use_batched_activation_format
                else oracle.mk.FusedMoEActivationFormat.Standard
            )
            supported, reason = experts_cls.is_supported_config(
                experts_cls,
                config,
                oracle.kMxfp4Static,
                activation_key,
                activation_format,
            )
            if supported:
                oracle.logger.info_once(
                    "Using 'EMULATION' Mxfp4 MoE backend on Hygon "
                    "(FlagGems Triton dequantization)."
                )
                return oracle.Mxfp4MoeBackend.EMULATION, experts_cls
            raise ValueError(
                "Hygon MXFP4 MoE emulation does not support this deployment"
                + (f" since {reason}." if reason else ".")
            )
        return original(config, activation_key=activation_key)

    select_mxfp4_moe_backend_fl._vllm_fl_hygon_mxfp4 = True
    oracle.select_mxfp4_moe_backend = select_mxfp4_moe_backend_fl
    quant.select_mxfp4_moe_backend = select_mxfp4_moe_backend_fl

    # Other modules may have imported the oracle function before this patch.
    for module in tuple(sys.modules.values()):
        if module is None or module in (oracle, quant):
            continue
        try:
            if vars(module).get("select_mxfp4_moe_backend") is original:
                module.select_mxfp4_moe_backend = select_mxfp4_moe_backend_fl
        except Exception:
            continue


def install_hygon_mxfp4_moe() -> bool:
    """Install the Hygon MXFP4 MoE emulation backend.

    Returns True once the backend is available and False when vLLM or the
    plugin MoE path does not provide the expected interfaces, leaving upstream
    behaviour untouched. Idempotent.
    """
    global _INSTALLED, _EXPERTS_CLS
    if _INSTALLED:
        return True

    try:
        from vllm.model_executor.layers.fused_moe.oracle import mxfp4 as oracle
        from vllm.model_executor.layers.quantization import mxfp4 as quant
    except Exception as exc:  # pragma: no cover - older vLLM layout
        logger.warning(
            "vLLM's MXFP4 MoE oracle is unavailable (%s); Hygon MXFP4 MoE "
            "keeps the upstream backend selection",
            exc,
        )
        return False

    try:
        experts_cls = _build_experts_cls()
    except Exception as exc:  # pragma: no cover - plugin MoE path unavailable
        logger.warning(
            "Hygon MXFP4 emulation experts could not be built (%s); keeping "
            "upstream MXFP4 backend selection",
            exc,
        )
        return False

    _install_mxfp4_op_overrides()
    _install_cuda_ops()
    _patch_backend_selection(oracle, quant, experts_cls)

    _EXPERTS_CLS = experts_cls
    _INSTALLED = True
    logger.info(
        "Hygon: MXFP4 MoE checkpoints now run through the EMULATION backend "
        "with pure-PyTorch dequantization and the FlagGems Triton MoE path"
    )
    return True
