# Copyright (c) 2026 BAAI. All rights reserved.

"""Dispatched WNA16 experts and the FlagGems packed GEMM implementation."""

import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonWNA16Experts
from vllm.model_executor.layers.fused_moe.fused_moe import try_get_optimal_moe_config
from vllm.model_executor.layers.fused_moe.modular_kernel import ExpertTokensMetadata
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.triton_utils import tl

from vllm_fl.dispatch import CachedOp
from vllm_fl.dispatch.capabilities import get_flaggems_operator
from vllm_fl.ops.fused_moe.activation import apply_moe_activation

_moe_align_block_size = CachedOp("moe_align_block_size")
_fused_moe_wna16 = CachedOp("fused_moe_wna16")
_moe_sum = CachedOp("moe_sum")
_COMPUTE_TYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}


class FLWNA16Experts(TritonWNA16Experts):
    """Run grouped W4A16 projections using the configured MoE providers."""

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
        expert_tokens_meta: ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        quant = self.quant_config
        experts, tokens, width, hidden, top_k = self.moe_problem_size(
            hidden_states, w1, w2, topk_ids
        )
        config = try_get_optimal_moe_config(
            w1.shape,
            w2.shape,
            top_k,
            quant.config_name(hidden_states.dtype),
            tokens,
            block_shape=self.block_shape,
        )
        compute_type = _COMPUTE_TYPES[hidden_states.dtype]
        routes = _moe_align_block_size(
            topk_ids,
            config["BLOCK_SIZE_M"],
            experts if global_num_experts == -1 else global_num_experts,
            expert_map,
            ignore_invalid_experts=True,
        )
        gate_up = _resize_cache(workspace2, (tokens, top_k, width))
        intermediate = _resize_cache(
            workspace13,
            (tokens * top_k, self.adjust_N_for_activation(width, activation)),
        )
        down = _resize_cache(workspace2, (tokens, top_k, hidden))

        _fused_moe_wna16(
            hidden_states,
            w1,
            gate_up,
            self.w1_scale,
            quant.w1_zp,
            topk_weights,
            *routes,
            mul_routed_weight=False,
            top_k=top_k,
            config=config,
            compute_type=compute_type,
            use_int8_w8a16=False,
            use_int4_w4a16=True,
            block_shape=self.block_shape,
        )
        if (
            activation in (MoEActivation.SILU, MoEActivation.GELU)
            and quant.gemm1_clamp_limit is None
        ):
            apply_moe_activation(activation, intermediate, gate_up.view(-1, width))
        else:
            self.activation(activation, intermediate, gate_up.view(-1, width))

        # Alignment can also discard out-of-range routes without an expert map.
        down.zero_()
        _fused_moe_wna16(
            intermediate,
            w2,
            down,
            self.w2_scale,
            quant.w2_zp,
            topk_weights,
            *routes,
            mul_routed_weight=not apply_router_weight_on_input,
            top_k=1,
            config=config,
            compute_type=compute_type,
            use_int8_w8a16=False,
            use_int4_w4a16=True,
            block_shape=self.block_shape,
        )
        _moe_sum(down, output)


def flaggems_fused_moe_wna16(
    A,
    B,
    C,
    B_scale,
    B_zp,
    topk_weights,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_padded,
    mul_routed_weight,
    top_k,
    config,
    compute_type,
    use_int8_w8a16,
    use_int4_w4a16,
    block_shape,
):
    dispatch_fused_moe_kernel = get_flaggems_operator("dispatch_fused_moe_kernel")

    return dispatch_fused_moe_kernel(
        A,
        B,
        C,
        None,
        B_scale,
        B_zp,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        top_k,
        config,
        compute_type,
        False,
        False,
        use_int8_w8a16,
        use_int4_w4a16,
        False,
        block_shape=block_shape,
    )


__all__ = ["FLWNA16Experts"]
