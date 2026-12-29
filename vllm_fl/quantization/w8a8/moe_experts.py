# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Hardware-specific experts adapters for dynamic per-token W8A8 MoE."""

from __future__ import annotations

import torch
import torch.nn.functional as F

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
    TritonExperts,
)
from vllm.model_executor.layers.fused_moe.fused_moe import (
    fused_experts as _vllm_fused_experts,
)


def _flaggems_fused_experts_impl(**kwargs) -> torch.Tensor:
    """Resolve FlagGems lazily after the platform runtime is initialized."""
    from flaggems_vllm import fused_experts_impl

    from vllm_fl.ops.fused_moe.fused_moe_utils import (
        _fused_experts_impl_accepts_inplace,
    )

    if not _fused_experts_impl_accepts_inplace(fused_experts_impl):
        kwargs.pop("inplace", None)
    return fused_experts_impl(**kwargs)


def _dynamic_int8_qdq(value: torch.Tensor) -> torch.Tensor:
    """Emulate per-token symmetric INT8 quantization in the source dtype."""
    value_float = value.float()
    scale = value_float.abs().amax(dim=-1, keepdim=True) / 127.0
    safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    quantized = torch.round(value_float / safe_scale).clamp(-127, 127)
    return (quantized * scale).to(value.dtype)


def _w8a8_swiglu(gate_up: torch.Tensor, clamp_limit: float | None) -> torch.Tensor:
    """Apply vLLM's optional SwiGLU clamp before the second W8A8 quantization."""
    if clamp_limit is not None and clamp_limit > 0:
        # vLLM's pad-aware SwiGLU kernel computes in FP32 and writes the
        # activation in the GEMM output dtype before quantizing it again.
        gate, up = gate_up.float().chunk(2, dim=-1)
        return (
            F.silu(gate.clamp(max=clamp_limit)) * up.clamp(-clamp_limit, clamp_limit)
        ).to(gate_up.dtype)
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


def _native_w8a8_fused_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    expert_map: torch.Tensor | None,
    apply_router_weight_on_input: bool,
    *,
    clamp_limit: float | None = None,
) -> torch.Tensor:
    """Small-batch W8A8 MoE fallback using torch/torch_npu operations."""
    # The modular prepare stage has already applied input-side router weights.
    output = torch.zeros_like(hidden_states)
    local_ids = _local_expert_ids(topk_ids, expert_map)

    for slot in range(topk_ids.shape[1]):
        slot_ids = local_ids[:, slot].long()
        for expert_id_tensor in torch.unique(slot_ids):
            expert_id = int(expert_id_tensor.item())
            if expert_id < 0:
                continue
            token_mask = slot_ids == expert_id
            inputs = hidden_states[token_mask]
            route_weights = topk_weights[token_mask, slot].to(inputs.dtype)

            inputs = _dynamic_int8_qdq(inputs)
            gate_up_weight = w1[expert_id].to(inputs.dtype) * w1_scale[
                expert_id
            ].squeeze(-1).to(inputs.dtype).unsqueeze(-1)
            gate_up = torch.matmul(inputs, gate_up_weight.transpose(0, 1))
            if w1_bias is not None:
                gate_up = gate_up + w1_bias[expert_id].to(gate_up.dtype)
            intermediate = _dynamic_int8_qdq(_w8a8_swiglu(gate_up, clamp_limit))

            down_weight = w2[expert_id].to(intermediate.dtype) * w2_scale[
                expert_id
            ].squeeze(-1).to(intermediate.dtype).unsqueeze(-1)
            expert_output = torch.matmul(intermediate, down_weight.transpose(0, 1))
            if w2_bias is not None:
                expert_output = expert_output + w2_bias[expert_id].to(
                    expert_output.dtype
                )
            if not apply_router_weight_on_input:
                expert_output = expert_output * route_weights.unsqueeze(-1)
            output[token_mask] += expert_output

    return output


def _is_ascend_npu_tensor(value: torch.Tensor) -> bool:
    return value.device.type == "npu"


def _local_expert_ids(
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None,
) -> torch.Tensor:
    local_ids = topk_ids.long()
    if expert_map is None:
        return local_ids
    mapped = torch.index_select(
        expert_map,
        0,
        local_ids.clamp(min=0).flatten(),
    ).view_as(local_ids)
    return torch.where(local_ids >= 0, mapped, -1)


def _ascend_w8a8_grouped_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    expert_map: torch.Tensor | None,
    apply_router_weight_on_input: bool,
    *,
    clamp_limit: float | None = None,
) -> torch.Tensor:
    """Run dynamic W8A8 experts with native Ascend grouped matmuls."""
    import torch_npu

    if hidden_states.dtype == torch.bfloat16:
        scale_dtype = torch.bfloat16
    elif hidden_states.dtype == torch.float16:
        scale_dtype = torch.float32
    else:
        raise TypeError(
            "Ascend grouped W8A8 experts require bfloat16 or float16 inputs, "
            f"got {hidden_states.dtype}"
        )

    tokens, top_k = topk_ids.shape
    if tokens == 0:
        return hidden_states.new_empty((0, w2.shape[1]))

    local_ids = _local_expert_ids(topk_ids, expert_map).flatten()
    routed_rows = torch.where((local_ids >= 0) & (local_ids < w1.shape[0]))[0]
    routed = hidden_states.new_zeros((tokens * top_k, w2.shape[1]))
    if routed_rows.numel() == 0:
        return routed.view(tokens, top_k, w2.shape[1]).sum(dim=1)

    expert_ids, order = torch.sort(local_ids[routed_rows])
    routed_rows = routed_rows[order]
    counts = torch.bincount(expert_ids.long(), minlength=w1.shape[0]).to(torch.int64)
    # The modular prepare stage has already applied input-side router weights.
    expanded = hidden_states[routed_rows // top_k].contiguous()
    route_weights = topk_weights.flatten()[routed_rows].to(hidden_states.dtype)

    def quantized_grouped_matmul(
        value: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        quantized, per_token_scale = torch_npu.npu_dynamic_quant(value)
        return torch_npu.npu_grouped_matmul(
            x=[quantized],
            weight=[weight.transpose(1, 2)],
            bias=None if bias is None else [bias],
            scale=[weight_scale.squeeze(-1).to(scale_dtype)],
            per_token_scale=[per_token_scale],
            group_list=counts,
            split_item=2,
            group_type=0,
            group_list_type=1,
            output_dtype=hidden_states.dtype,
        )[0]

    gate_up = quantized_grouped_matmul(expanded, w1, w1_scale, w1_bias)
    activated = (
        _w8a8_swiglu(gate_up, clamp_limit)
        if clamp_limit is not None and clamp_limit > 0
        else torch_npu.npu_swiglu(gate_up, dim=-1)
    )
    expert_output = quantized_grouped_matmul(activated, w2, w2_scale, w2_bias)
    if not apply_router_weight_on_input:
        expert_output = (
            expert_output.float() * route_weights.float().unsqueeze(-1)
        ).to(hidden_states.dtype)
    routed[routed_rows] = expert_output
    return routed.view(tokens, top_k, w2.shape[1]).sum(dim=1)


def _validate_w8a8_contract(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: MoEActivation,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
) -> None:
    """Validate the exact channel-wise FlagGems W8A8 tensor contract."""
    if activation is not MoEActivation.SILU:
        raise NotImplementedError(
            "FlagGems fused_experts_impl currently supports only silu, "
            f"got {activation.value}"
        )
    if hidden_states.ndim != 2 or not hidden_states.is_contiguous():
        raise ValueError("FlagGems W8A8 MoE requires contiguous [M, K] activations")
    if w1.ndim != 3 or w2.ndim != 3:
        raise ValueError("FlagGems W8A8 MoE requires 3D expert weights")
    if w1.dtype != torch.int8 or w2.dtype != torch.int8:
        raise TypeError("FlagGems W8A8 MoE expert weights must be int8")
    if w1.shape[0] != w2.shape[0] or hidden_states.shape[1] != w1.shape[2]:
        raise ValueError("FlagGems W8A8 MoE weight shapes are incompatible")
    expected_w1_width = w2.shape[2] * (2 if activation.is_gated else 1)
    if w1.shape[1] != expected_w1_width:
        raise ValueError(
            "FlagGems W8A8 MoE gate/up and down-projection shapes are incompatible"
        )
    if w1.stride(-1) != 1 or w2.stride(-1) != 1:
        raise ValueError("FlagGems W8A8 MoE weights must be contiguous in K")
    if topk_weights.shape != topk_ids.shape or topk_ids.ndim != 2:
        raise ValueError("FlagGems W8A8 MoE requires matching [M, top_k] routing")
    if topk_ids.shape[0] != hidden_states.shape[0]:
        raise ValueError("FlagGems W8A8 MoE routing and activation rows must match")
    if topk_weights.stride(-1) != 1 or topk_ids.stride(-1) != 1:
        raise ValueError("FlagGems W8A8 MoE routing must be contiguous in top_k")

    expected_w1_scale = (w1.shape[0], w1.shape[1], 1)
    expected_w2_scale = (w2.shape[0], w2.shape[1], 1)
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
        raise TypeError("FlagGems W8A8 MoE weight scales must be float32")
    if not w1_scale.is_contiguous() or not w2_scale.is_contiguous():
        raise ValueError("FlagGems W8A8 MoE weight scales must be contiguous")
    if w1_scale.device != w1.device or w2_scale.device != w2.device:
        raise ValueError("FlagGems W8A8 MoE weights and scales must share a device")

    expected_w1_bias = (w1.shape[0], w1.shape[1])
    expected_w2_bias = (w2.shape[0], w2.shape[1])
    if w1_bias is not None and tuple(w1_bias.shape) != expected_w1_bias:
        raise ValueError(f"w1_bias must have shape {expected_w1_bias}")
    if w2_bias is not None and tuple(w2_bias.shape) != expected_w2_bias:
        raise ValueError(f"w2_bias must have shape {expected_w2_bias}")


class VllmFunctionalW8A8Experts(TritonExperts):
    """Run NVIDIA W8A8 MoE through vLLM's native functional operators.

    The bridge changes only the modular input contract: prepare leaves the
    first activation in floating point, then vLLM ``fused_experts`` performs
    both dynamic per-token quantization steps and the Triton expert kernels.
    It never imports or dispatches through FlagGems.
    """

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

        quant_config = self.quant_config
        if not quant_config.use_int8_w8a8:
            raise ValueError(
                "VllmFunctionalW8A8Experts requires an INT8 W8A8 quant config"
            )
        if not quant_config.per_act_token_quant or quant_config.block_shape is not None:
            raise ValueError(
                "VllmFunctionalW8A8Experts requires dynamic per-token/channel-wise INT8"
            )
        if getattr(self, "_lora_context", None) is not None:
            raise NotImplementedError(
                "The vLLM functional W8A8 MoE bridge does not support LoRA"
            )
        if a1q_scale is not None or a2_scale is not None:
            raise ValueError(
                "W8A8 activation was quantized before the vLLM functional "
                "experts bridge; expected an unquantized floating-point input"
            )
        if hidden_states.dtype not in {
            torch.float32,
            torch.float16,
            torch.bfloat16,
        }:
            raise TypeError(
                "W8A8 functional experts require floating-point hidden states, "
                f"got {hidden_states.dtype}"
            )

        # Dynamic W8A8 applies top-1 weights during modular PREPARE.
        # Native fused_experts handles -1 routes itself.
        if apply_router_weight_on_input and hasattr(mk, "RouterWeightApplication"):
            topk_weights = torch.ones_like(topk_weights)
            apply_router_weight_on_input = False
        result = _vllm_fused_experts(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            quant_config=quant_config,
        )
        output.copy_(result)


class FlagGemsW8A8Experts(TritonExperts):
    """Keep inputs floating-point and let FlagGems own the full W8A8 pipeline.

    The checkpoint contract is ``w1=[E,2I,K]``, ``w2=[E,K,I]`` with
    per-channel scales ``[E,2I,1]`` and ``[E,K,1]``. FlagGems produces the
    two dynamic activation scales internally as ``[M,1]`` and
    ``[M*top_k,1]``.
    """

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

        quant_config = self.quant_config
        if not quant_config.use_int8_w8a8:
            raise ValueError("FlagGemsW8A8Experts requires an INT8 W8A8 quant config")
        if not quant_config.per_act_token_quant or quant_config.block_shape is not None:
            raise ValueError(
                "FlagGemsW8A8Experts requires dynamic per-token/channel-wise INT8"
            )
        if getattr(self, "_lora_context", None) is not None:
            raise NotImplementedError(
                "The FlagGems W8A8 MoE adapter does not support LoRA"
            )
        if a1q_scale is not None or a2_scale is not None:
            raise ValueError(
                "W8A8 activation was quantized before the FlagGems experts "
                "adapter; expected an unquantized floating-point input"
            )
        if hidden_states.dtype not in {
            torch.float32,
            torch.float16,
            torch.bfloat16,
        }:
            raise TypeError(
                "W8A8 functional experts require floating-point hidden states, "
                f"got {hidden_states.dtype}"
            )

        _validate_w8a8_contract(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            quant_config.w1_scale,
            quant_config.w2_scale,
            quant_config.w1_bias,
            quant_config.w2_bias,
        )

        # Quantization metadata can override the model after oracle selection.
        config = self.activation_config
        clamp_limit = config.clamp_limit
        ascend = _is_ascend_npu_tensor(hidden_states)
        if (
            (not ascend and clamp_limit is not None)
            or getattr(config, "alpha", 1.0) != 1.0
            or getattr(config, "beta", 0.0) != 0.0
            or getattr(config, "activation_situ_beta", None) is not None
            or getattr(config, "activation_situ_linear_beta", None) is not None
        ):
            raise NotImplementedError("Unsupported FlagGems W8A8 activation parameters")
        if ascend:
            # Ascend policy selects the provider. The vendor provider checks
            # the checkpoint's bias contract before using grouped CANN matmul.
            from vllm_fl.dispatch import call_op

            result = call_op(
                "w8a8_moe_experts",
                hidden_states=hidden_states,
                w1=w1,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                w1_scale=quant_config.w1_scale,
                w2_scale=quant_config.w2_scale,
                w1_bias=quant_config.w1_bias,
                w2_bias=quant_config.w2_bias,
                expert_map=expert_map,
                apply_router_weight_on_input=apply_router_weight_on_input,
                activation=activation.value,
                global_num_experts=global_num_experts,
                clamp_limit=clamp_limit,
            )
        else:
            from vllm_fl.ops.fused_moe.provider_inputs import prepare_fused_routes

            topk_weights, topk_ids = prepare_fused_routes(
                topk_weights, topk_ids, apply_router_weight_on_input
            )
            apply_router_weight_on_input = False
            result = _flaggems_fused_experts_impl(
                hidden_states=hidden_states,
                w1=w1,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                inplace=False,
                activation=activation.value,
                apply_router_weight_on_input=apply_router_weight_on_input,
                use_fp8_w8a8=False,
                use_int8_w8a8=True,
                use_int8_w8a16=False,
                use_int4_w4a16=False,
                per_channel_quant=True,
                global_num_experts=global_num_experts,
                expert_map=expert_map,
                w1_scale=quant_config.w1_scale,
                w2_scale=quant_config.w2_scale,
                a1_scale=None,
                a2_scale=None,
                block_shape=None,
                w1_bias=quant_config.w1_bias,
                w2_bias=quant_config.w2_bias,
            )
        output.copy_(result)


__all__ = [
    "FlagGemsW8A8Experts",
    "VllmFunctionalW8A8Experts",
]
