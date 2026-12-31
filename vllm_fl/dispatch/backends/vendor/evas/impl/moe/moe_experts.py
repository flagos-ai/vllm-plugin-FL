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
"""EVAS experts adapter for block-scaled FP8 MoE."""

from __future__ import annotations

import os
from inspect import signature

import torch
import triton

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts

_BLOCK = 128


def _resolve_fuse_silu(native_expert_split: bool) -> bool:
    """Resolve whether fused_moe should fuse SiLU + inline FP8 quant.

    Explicit override via ``VLLM_FL_MOE_FUSE_SILU`` ("1"/"0"). When unset,
    native EP=2 ``split_dim=0`` weights enable fused SiLU (unlocking the
    Tier-2 single-barrier inline-quant path in ``flaggems_vllm``), while
    legacy feature-split weights keep ``fuse_silu=False``.
    """
    override = os.environ.get("VLLM_FL_MOE_FUSE_SILU", "").strip()
    if override == "1":
        return True
    if override == "0":
        return False
    return native_expert_split


def _expected_scale_shape(
    rows: int, n: int, k: int, block: int
) -> tuple[int, int, int]:
    return (rows, triton.cdiv(n, block), triton.cdiv(k, block))


def _validate_block_fp8_contract(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: MoEActivation,
    quant_config,
) -> None:
    """Fail loudly before launching on shapes the EVAS kernel would reject."""
    if activation is not MoEActivation.SILU:
        raise NotImplementedError(
            f"EVAS FP8 block MoE supports only silu, got {activation.value}"
        )
    if hidden_states.ndim != 2 or not hidden_states.is_contiguous():
        raise ValueError("EVAS FP8 block MoE requires contiguous [M, K] activations")
    if hidden_states.dtype not in {
        torch.float32,
        torch.float16,
        torch.bfloat16,
    }:
        raise TypeError(
            "EVAS FP8 block MoE requires floating-point hidden states, got "
            f"{hidden_states.dtype}"
        )
    _validate_loaded_block_fp8_weights(w1, w2, quant_config)
    if hidden_states.shape[1] != w1.shape[2]:
        raise ValueError("hidden size does not match the Gate/Up input dimension")
    if any(t.device != hidden_states.device for t in (w1, w2, topk_weights, topk_ids)):
        raise ValueError("EVAS FP8 block MoE tensors must share a device")
    if topk_weights.shape != topk_ids.shape or topk_ids.ndim != 2:
        raise ValueError("topk_weights and topk_ids must have the same 2D shape")
    if topk_ids.shape[0] != hidden_states.shape[0]:
        raise ValueError("topk routing shape does not match hidden_states")
    if topk_weights.stride(-1) != 1 or topk_ids.stride(-1) != 1:
        raise ValueError("topk routing must be contiguous in its last dimension")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("topk_ids must use an integer dtype")


def _validate_loaded_block_fp8_weights(w1, w2, quant_config) -> None:
    if quant_config.quant_dtype != torch.float8_e4m3fn:
        raise TypeError(
            "EVAS FP8 block MoE requires float8_e4m3fn activations, got "
            f"{quant_config.quant_dtype}"
        )
    if not quant_config.is_block_quantized or list(quant_config.block_shape) != [
        _BLOCK,
        _BLOCK,
    ]:
        raise ValueError(
            "EVAS FP8 block MoE requires block_shape=[128, 128], got "
            f"{quant_config.block_shape}"
        )
    if w1.dim() != 3 or w2.dim() != 3:
        raise ValueError("EVAS FP8 block MoE requires 3D expert weights")
    if w1.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
        raise TypeError("EVAS FP8 block MoE weights must be float8_e4m3fn")
    if w1.stride(-1) != 1 or w2.stride(-1) != 1:
        raise ValueError("EVAS FP8 block MoE weights must be contiguous in K")
    if w1.shape[0] != w2.shape[0]:
        raise ValueError("Gate/Up and Down must have the same expert count")
    if min(w1.shape) <= 0 or (
        w1.shape[1], w1.shape[2]
    ) != (2 * w2.shape[2], w2.shape[1]):
        raise ValueError("Down weight shape is incompatible with Gate/Up")
    w1_scale = quant_config.w1_scale
    w2_scale = quant_config.w2_scale
    expected_w1_scale = _expected_scale_shape(
        w1.shape[0], w1.shape[1], w1.shape[2], _BLOCK
    )
    expected_w2_scale = _expected_scale_shape(
        w2.shape[0], w2.shape[1], w2.shape[2], _BLOCK
    )
    if w1_scale is None or tuple(w1_scale.shape) != expected_w1_scale:
        raise ValueError(
            f"w1_scale must have shape {expected_w1_scale}, "
            f"got {None if w1_scale is None else tuple(w1_scale.shape)}"
        )
    if w2_scale is None or tuple(w2_scale.shape) != expected_w2_scale:
        raise ValueError(
            f"w2_scale must have shape {expected_w2_scale}, "
            f"got {None if w2_scale is None else tuple(w2_scale.shape)}"
        )
    if w1_scale.dtype != torch.float32 or w2_scale.dtype != torch.float32:
        raise TypeError("EVAS FP8 block MoE weight scales must be float32")
    if any(t.device != w1.device for t in (w2, w1_scale, w2_scale)):
        raise ValueError("EVAS FP8 block MoE weights and scales must share a device")


def _validate_split_dim(name, tensor, *, gated=False):
    split_dim = getattr(tensor, "split_dim", None)
    if split_dim is None:
        return None
    axis = split_dim()
    if type(axis) is not int or not -1 <= axis < tensor.ndim:
        raise ValueError(f"EVAS FP8 MoE {name} has invalid split_dim {axis!r}")

    unzip = getattr(torch.ops.lpu, "unzip_double_die_tensor", None)
    if axis < 0 or unzip is None:
        return axis

    # Gate/Up can retain a physical [E, 2, I, K] descriptor after flattening.
    shapes = [list(tensor.shape)]
    if gated and axis == 2 and tensor.shape[1] % 2 == 0:
        e, n, k = tensor.shape
        shapes.append([e, 2, n // 2, k])
    # The LPU API cannot unzip a singleton split extent.
    if all(shape[axis] <= 1 for shape in shapes):
        return axis
    actual = tuple(tuple(shard.shape) for shard in unzip(tensor))
    for shape in shapes:
        left, right = shape.copy(), shape.copy()
        left[axis] = (shape[axis] + 1) // 2
        right[axis] = shape[axis] // 2
        if actual == (tuple(left), tuple(right)):
            return axis
    raise ValueError(
        f"EVAS FP8 MoE {name} has incompatible physical shard shapes {actual} "
        f"for logical shape {tuple(tensor.shape)} and split_dim={axis}"
    )


def _evas_unquantized_moe_provider(activation: MoEActivation):
    """Resolve the EVAS two-stage MoE provider under the dispatch policy.

    The EVAS branch cannot go through the generic ``fused_moe`` op: its
    compiler does not lower the Triton kernel and the Evas kernel is a
    two-stage API the single-call op cannot drive.  The provider is therefore
    selected here, with the same capability and user-policy checks the generic
    selector would apply:

    * ``use_flaggems_op("fused_moe")`` (env whitelist/blacklist and platform
      config) must allow the op;
    * only the unquantized silu path is implemented by the provider;
    * the provider entry must be importable and callable.

    A configuration that fails these checks raises instead of silently
    entering a path the provider does not own; the caller keeps the user's
    setting authoritative.
    """
    if activation != MoEActivation.SILU:
        raise ValueError(
            "EVAS unquantized MoE supports activation='silu' only, got "
            f"{activation.value!r}; use a supported backend or model."
        )
    from vllm_fl.utils import use_flaggems_op

    if not use_flaggems_op("fused_moe"):
        raise RuntimeError(
            "EVAS unquantized MoE runs through flaggems_vllm.fused_experts_impl "
            "and requires fused_moe to be enabled (VLLM_FL_FLAGOS_WHITELIST or "
            "the platform flagos_blacklist); it is disabled in this config."
        )
    try:
        from flaggems_vllm import fused_experts_impl
    except ImportError as exc:
        raise RuntimeError(
            "EVAS unquantized MoE requires flaggems_vllm.fused_experts_impl, "
            "which is not importable in this environment"
        ) from exc
    if not callable(fused_experts_impl):
        raise RuntimeError("flaggems_vllm.fused_experts_impl is not callable")
    return fused_experts_impl


class EvasUnquantizedExperts(TritonExperts):
    """Bind the EVAS two-stage MoE provider when building the loaded kernel."""

    def __init__(
        self, moe_config: mk.FusedMoEConfig, quant_config: mk.FusedMoEQuantConfig
    ):
        super().__init__(moe_config, quant_config)
        provider = _evas_unquantized_moe_provider(moe_config.activation)
        try:
            signature(provider).bind(
                None,
                None,
                None,
                None,
                None,
                **self._provider_kwargs(moe_config.activation),
            )
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "flaggems_vllm.fused_experts_impl is incompatible with "
                f"EVAS unquantized MoE: {exc}"
            ) from exc
        self._provider = provider

    def _provider_kwargs(
        self,
        activation,
        global_num_experts=-1,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        apply_router_weight_on_input=False,
    ):
        return dict(
            inplace=False,
            activation=activation.value,
            apply_router_weight_on_input=apply_router_weight_on_input,
            use_fp8_w8a8=self.quant_config.use_fp8_w8a8,
            use_int8_w8a8=self.quant_config.use_int8_w8a8,
            use_int8_w8a16=self.quant_config.use_int8_w8a16,
            use_int4_w4a16=self.quant_config.use_int4_w4a16,
            per_channel_quant=self.per_act_token_quant,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            w1_scale=self.w1_scale,
            w2_scale=self.w2_scale,
            a1_scale=a1q_scale,
            a2_scale=a2_scale,
            block_shape=self.block_shape,
            w1_bias=self.w1_bias,
            w2_bias=self.w2_bias,
        )

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        output.copy_(
            self._provider(
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                **self._provider_kwargs(
                    activation,
                    global_num_experts,
                    expert_map,
                    a1q_scale,
                    a2_scale,
                    apply_router_weight_on_input,
                ),
            )
        )


class EvasFP8BlockExperts(TritonExperts):
    """Keep activations floating point and let FlagGems own the block FP8 MoE.

    The checkpoint contract is ``w1=[E, 2I, K]``, ``w2=[E, K, I]`` with
    ``weight_scale_inv`` blocks of ``[128, 128]``. The EVAS kernel quantizes
    both activations dynamically (per token, 128-channel blocks), so the
    modular prepare stage must hand it an unquantized input.
    """

    def __init__(
        self, moe_config: mk.FusedMoEConfig, quant_config: mk.FusedMoEQuantConfig
    ):
        super().__init__(moe_config, quant_config)
        # The EVAS provider accepts these keywords but does not implement their
        # activation semantics. Reject explicit values instead of ignoring them.
        if any(
            value is not None
            for value in (
                quant_config.gemm1_alpha,
                quant_config.gemm1_beta,
                quant_config.gemm1_clamp_limit,
            )
        ):
            raise ValueError(
                "EVAS FP8 MoE does not support gemm1_alpha/beta/clamp_limit"
            )
        try:
            from flaggems_vllm import fused_experts_impl
        except ImportError as exc:
            raise RuntimeError(
                "EVAS FP8 MoE requires flaggems_vllm.fused_experts_impl"
            ) from exc
        if not callable(fused_experts_impl):
            raise RuntimeError("flaggems_vllm.fused_experts_impl is not callable")

        # Check the same call shape used by apply, without invoking the provider.
        provider_kwargs = self._provider_kwargs()
        try:
            signature(fused_experts_impl).bind(**provider_kwargs)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "flaggems_vllm.fused_experts_impl is incompatible with EVAS FP8 MoE: "
                f"{exc}"
            ) from exc
        self._provider = fused_experts_impl

        self._loaded_weights = None
        self._native_expert_split = False

    def bind_loaded_weights(self, w13, w2) -> None:
        quant = self.quant_config
        _validate_loaded_block_fp8_weights(w13, w2, quant)
        tensors = (w13, w2, quant.w1_scale, quant.w2_scale)
        w13_split = _validate_split_dim("w13_weight", w13, gated=True)
        _validate_split_dim("w2_weight", w2)
        _validate_split_dim("w13_scale", quant.w1_scale, gated=True)
        _validate_split_dim("w2_scale", quant.w2_scale)
        self._native_expert_split = w13_split == 0
        self._loaded_weights = tensors

    def _provider_kwargs(
        self,
        *,
        hidden_states=None,
        w1=None,
        w2=None,
        topk_weights=None,
        topk_ids=None,
        activation="silu",
        apply_router_weight_on_input=False,
        global_num_experts=-1,
        expert_map=None,
        fuse_silu=False,
    ):
        return dict(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            inplace=False,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            use_fp8_w8a8=True,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            w1_scale=self.quant_config.w1_scale,
            w2_scale=self.quant_config.w2_scale,
            a1_scale=None,
            a2_scale=None,
            block_shape=list(self.quant_config.block_shape),
            w1_bias=self.quant_config.w1_bias,
            w2_bias=self.quant_config.w2_bias,
            gemm1_alpha=self.quant_config.gemm1_alpha,
            gemm1_beta=self.quant_config.gemm1_beta,
            gemm1_clamp_limit=self.quant_config.gemm1_clamp_limit,
            fuse_silu=fuse_silu,
        )

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        del workspace13, workspace2, expert_tokens_meta

        if getattr(self, "_lora_context", None) is not None:
            raise NotImplementedError(
                "The Evas FP8 block MoE adapter does not support LoRA"
            )
        if a1q_scale is not None or a2_scale is not None:
            raise ValueError(
                "FP8 activations were quantized before the EVAS experts "
                "adapter; expected an unquantized floating-point input"
            )

        _validate_block_fp8_contract(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            self.quant_config,
        )

        if self._loaded_weights is not None and any(
            actual is not bound
            for actual, bound in zip(
                (w1, w2, self.quant_config.w1_scale, self.quant_config.w2_scale),
                self._loaded_weights,
            )
        ):
            raise ValueError("EVAS FP8 MoE weight replacement requires post-load binding")

        result = self._provider(
            **self._provider_kwargs(
                hidden_states=hidden_states,
                w1=w1,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=activation.value,
                apply_router_weight_on_input=apply_router_weight_on_input,
                global_num_experts=global_num_experts,
                expert_map=expert_map,
                fuse_silu=_resolve_fuse_silu(self._native_expert_split),
            )
        )
        output.copy_(result)


__all__ = [
    "EvasFP8BlockExperts",
]
