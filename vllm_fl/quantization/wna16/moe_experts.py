# Copyright (c) 2026 BAAI. All rights reserved.

"""Dispatched WNA16 experts and the FlagGems packed GEMM implementation."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonWNA16Experts
from vllm.model_executor.layers.fused_moe.fused_moe import try_get_optimal_moe_config
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import ExpertTokensMetadata
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.triton_utils import tl

from .packed import (
    EXPERT_PROJECTIONS,
    GPTQ_FIELDS,
    local_tensor,
    prepare_expert,
    supports_grouped_shard,
)
from vllm_fl.dispatch import (
    BackendImplKind,
    CachedOp,
    get_default_manager,
    get_policy,
    resolve_op,
)
from vllm_fl.dispatch.capabilities import get_flaggems_operator
from vllm_fl.ops.fused_moe.activation import apply_moe_activation

# Limit temporary routed activations and per-expert gather indices.
_MAX_ROUTES_PER_CHUNK = 16384
_MAX_ACT_ORDER_TOKENS = 1024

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


def _apply_grouped(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    scales13: torch.Tensor,
    scales2: torch.Tensor,
    zeros13: torch.Tensor | None,
    zeros2: torch.Tensor | None,
    *,
    bits: int,
    group_size: int,
    project: Callable,
    align: Callable,
    silu_and_mul: Callable,
    moe_sum: Callable,
) -> torch.Tensor:
    topk = topk_ids.shape[1]
    block_shape = [0, group_size]
    config_dtype = "int4_w4a16" if bits == 4 else "int8_w8a16"
    output = torch.empty_like(x)
    # Bound the intermediate activations by the number of routed tokens.
    chunk = _MAX_ROUTES_PER_CHUNK // topk
    for start in range(0, len(x), chunk):
        rows = slice(start, start + chunk)
        tokens = x[rows].contiguous()
        ids = topk_ids[rows].contiguous()
        config = try_get_optimal_moe_config(
            w13.shape, w2.shape, topk, config_dtype, len(tokens), block_shape
        )
        sorted_ids, experts, count = align(ids, config["BLOCK_SIZE_M"], w13.size(0))
        options = dict(
            topk_weights=topk_weights[rows].contiguous(),
            sorted_token_ids=sorted_ids,
            expert_ids=experts,
            num_tokens_post_padded=count,
            config=config,
            compute_type=tl.bfloat16 if x.dtype == torch.bfloat16 else tl.float16,
            use_int8_w8a16=bits == 8,
            use_int4_w4a16=bits == 4,
            block_shape=block_shape,
        )
        gate_up = x.new_empty((len(tokens), topk, w13.shape[1]))
        project(
            tokens,
            w13,
            gate_up,
            B_scale=scales13,
            B_zp=zeros13,
            mul_routed_weight=False,
            top_k=topk,
            **options,
        )
        activated = silu_and_mul(None, gate_up.flatten(0, 1))
        down = x.new_empty((len(tokens), topk, x.shape[-1]))
        project(
            activated,
            w2,
            down,
            B_scale=scales2,
            B_zp=zeros2,
            mul_routed_weight=True,
            top_k=1,
            **options,
        )
        moe_sum(down, output[rows])
    return output


class FLPackedWNA16Experts(FusedMoEMethodBase):
    """Load rank-local WNA16 experts and execute the selected weight layout."""

    def __init__(
        self,
        moe: FusedMoEConfig,
        *,
        bits: int,
        group_size: int,
        execute: Callable,
        awq_method: FusedMoEMethodBase | None = None,
    ) -> None:
        super().__init__(moe)
        self.bits = bits
        self.group_size = group_size
        self.execute = execute
        self.awq_method = awq_method

    @classmethod
    def select(
        cls,
        layer: torch.nn.Module,
        bits: int,
        group_size: int,
        awq_method: FusedMoEMethodBase | None = None,
    ) -> FLPackedWNA16Experts | None:
        """Select a compatible projection before allocating packed weights."""
        if bits not in (4, 8) or not cls.supports_layer(layer, group_size):
            return None
        try:
            candidates = get_default_manager().resolve_candidates("fused_moe_wna16")
            # The reference implementation only handles symmetric INT4.
            gemm = next(
                (
                    candidate.fn
                    for candidate in candidates
                    if candidate.kind != BackendImplKind.REFERENCE
                    or (bits == 4 and awq_method is None)
                ),
                None,
            )
            if gemm is None:
                raise RuntimeError(f"No compatible packed W{bits}A16 MoE projection")
            execute = partial(
                _apply_grouped,
                bits=bits,
                group_size=group_size,
                project=gemm,
                align=resolve_op("moe_align_block_size"),
                silu_and_mul=resolve_op("silu_and_mul"),
                moe_sum=resolve_op("moe_sum"),
            )
        except RuntimeError:
            if get_policy().strict:
                raise
            return None
        return cls(
            layer.moe_config,
            bits=bits,
            group_size=group_size,
            execute=execute,
            awq_method=awq_method,
        )

    @staticmethod
    def supports_layer(layer: torch.nn.Module, group_size: int) -> bool:
        """Require full groups and an unmodified gated SiLU projection."""
        moe = layer.moe_config
        return (
            supports_grouped_shard(moe.intermediate_size, moe.tp_size, group_size)
            and moe.hidden_dim > 0
            and moe.hidden_dim % group_size == 0
            and moe.num_experts > 0
            and moe.num_experts == moe.num_local_experts == moe.num_logical_experts
            and moe.ep_size == 1
            and moe.activation is MoEActivation.SILU
            and not moe.moe_parallel_config.use_batched_activation_format
            and all(
                getattr(moe, field, None) is None
                for field in ("swiglu_limit", "swiglu_alpha", "swiglu_beta")
            )
            and not moe.has_bias
            and not moe.is_lora_enabled
            and not layer.apply_router_weight_on_input
            and moe.in_dtype in (torch.bfloat16, torch.float16)
        )

    def _validate_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        local_width: int,
        dtype: torch.dtype,
    ) -> None:
        if (
            not self.supports_layer(layer, self.group_size)
            or num_experts != self.moe.num_experts
            or hidden_size != self.moe.hidden_dim
            or local_width * self.moe.tp_size != self.moe.intermediate_size
            or dtype not in (torch.bfloat16, torch.float16)
        ):
            raise ValueError(
                "WNA16 expert weights do not match the configured MoE or TP layout"
            )

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **attrs,
    ) -> None:
        local_width = intermediate_size_per_partition
        self._validate_weights(
            layer, num_experts, hidden_size, local_width, params_dtype
        )
        tp = self.moe.tp_size
        if self.awq_method is not None:
            return self.awq_method.create_weights(
                layer,
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                params_dtype,
                **attrs,
            )
        self.loaded = set()

        def load(
            param: torch.nn.Parameter,
            value: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: int,
            return_success: bool = False,
        ) -> bool | None:
            field = weight_name.rsplit(".", 1)[-1].partition("_")[2]
            key = (expert_id, shard_id, field)
            if (
                not 0 <= expert_id < num_experts
                or shard_id not in EXPERT_PROJECTIONS
                or field not in GPTQ_FIELDS
                or key in self.loaded
            ):
                raise ValueError(f"Unexpected expert tensor {key}")
            tensor = local_tensor(
                value,
                field,
                shard_id,
                self.moe.tp_rank,
                tp,
                self.bits,
                self.group_size,
                hidden_size,
                self.moe.intermediate_size,
            )
            if tensor is not None:
                dest = param.data[expert_id]
                if shard_id != "w2":
                    dest = dest.narrow(
                        0, local_width if shard_id == "w3" else 0, local_width
                    )
                dest.copy_(tensor)
            self.loaded.add(key)
            return True if return_success else None

        for prefix, n, width in (
            ("w13", 2 * local_width, hidden_size),
            ("w2", hidden_size, local_width),
        ):
            for field, shape, dtype in (
                ("qweight", (num_experts, n, width * self.bits // 8), torch.uint8),
                ("scales", (num_experts, n, width // self.group_size), params_dtype),
                ("g_idx", (0,), torch.int32),
                ("qzeros", (0,), torch.int32),
            ):
                with torch.inference_mode(False):
                    param = torch.nn.Parameter(
                        torch.empty(shape, dtype=dtype), requires_grad=False
                    )
                param.weight_loader = load
                layer.register_parameter(f"{prefix}_{field}", param)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.awq_method is not None:
            return self.awq_method.process_weights_after_loading(layer)
        expected = self.moe.num_experts * len(EXPERT_PROJECTIONS) * len(GPTQ_FIELDS)
        if len(self.loaded) != expected:
            raise ValueError("Incomplete expert checkpoint")
        self.loaded.clear()

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        if self.awq_method is not None:
            return self.awq_method.get_fused_moe_quant_config(layer)
        return None

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: torch.nn.Module | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        return self.execute(
            x,
            topk_weights,
            topk_ids,
            layer.w13_qweight,
            layer.w2_qweight,
            layer.w13_scales,
            layer.w2_scales,
            layer.w13_qzeros if self.awq_method is not None else None,
            layer.w2_qzeros if self.awq_method is not None else None,
        )


class FLPackedWNA16ActOrderExperts(FLPackedWNA16Experts):
    """Load expert permutations and reorder routed activations per expert."""

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **attrs,
    ) -> None:
        local_width = intermediate_size_per_partition
        self._validate_weights(
            layer, num_experts, hidden_size, local_width, params_dtype
        )
        tp = self.moe.tp_size
        self.loaded = set()
        self.pending = {}
        with torch.inference_mode(False):
            for name, shape, dtype in (
                ("order", (num_experts, hidden_size), torch.int32),
                (
                    "packed13",
                    (num_experts, 2 * local_width, hidden_size * self.bits // 8),
                    torch.uint8,
                ),
                (
                    "packed2",
                    (num_experts, hidden_size, local_width * self.bits // 8),
                    torch.uint8,
                ),
                (
                    "scale13",
                    (num_experts, 2 * local_width, hidden_size // self.group_size),
                    params_dtype,
                ),
                (
                    "scale2",
                    (num_experts, hidden_size, local_width // self.group_size),
                    params_dtype,
                ),
            ):
                layer.register_buffer(
                    name, torch.empty(shape, dtype=dtype), persistent=False
                )

        def load(
            param: torch.nn.Parameter,
            value: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: int,
            return_success: bool = False,
        ) -> bool | None:
            field = weight_name.rsplit(".", 1)[-1].partition("_")[2]
            if (
                not 0 <= expert_id < num_experts
                or expert_id in self.loaded
                or shard_id not in EXPERT_PROJECTIONS
                or field not in GPTQ_FIELDS
            ):
                raise ValueError(f"Unexpected expert tensor {expert_id} {weight_name}")
            expert = self.pending.setdefault(
                expert_id, {s: {} for s in EXPERT_PROJECTIONS}
            )
            if field in expert[shard_id]:
                raise ValueError(
                    f"Duplicate expert tensor {expert_id} {shard_id} {field}"
                )
            expert[shard_id][field] = value
            if all(len(branch) == len(GPTQ_FIELDS) for branch in expert.values()):
                packed = prepare_expert(
                    expert,
                    self.moe.tp_rank,
                    tp,
                    params_dtype,
                    self.bits,
                    self.group_size,
                )
                banks = (
                    layer.order,
                    layer.packed13,
                    layer.packed2,
                    layer.scale13,
                    layer.scale2,
                )
                for bank, shard in zip(banks, packed):
                    if bank.shape[1:] != shard.shape:
                        raise ValueError("Unexpected packed expert shard shape")
                    bank[expert_id].copy_(shard)
                self.loaded.add(expert_id)
                del self.pending[expert_id]
            return True if return_success else None

        for prefix in ("w13", "w2"):
            for field in GPTQ_FIELDS:
                param = torch.nn.Parameter(torch.empty(0), requires_grad=False)
                param.weight_loader = load
                layer.register_parameter(f"{prefix}_{field}", param)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.pending or self.loaded != set(range(layer.order.shape[0])):
            raise ValueError("Incomplete packed expert bank")

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: torch.nn.Module | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        output = torch.empty_like(x)
        topk = topk_ids.shape[1]
        # Bound temporary gathered activations and route-specific input indices.
        chunk = min(_MAX_ACT_ORDER_TOKENS, _MAX_ROUTES_PER_CHUNK // topk)
        for start in range(0, len(x), chunk):
            rows = slice(start, start + chunk)
            tokens = x[rows]
            ids = topk_ids[rows].reshape(-1, 1)
            weights = topk_weights[rows].reshape(-1, 1)
            order = layer.order.index_select(0, ids.flatten().long()).view(
                len(tokens), topk, -1
            )
            routed = tokens[:, None, :].expand_as(order).gather(2, order.long())
            expert_output = self.execute(
                routed.flatten(0, 1),
                weights,
                ids,
                layer.packed13,
                layer.packed2,
                layer.scale13,
                layer.scale2,
                None,
                None,
            )
            torch.sum(
                expert_output.view(len(tokens), topk, -1), dim=1, out=output[rows]
            )
        return output


__all__ = [
    "FLWNA16Experts",
    "FLPackedWNA16Experts",
    "FLPackedWNA16ActOrderExperts",
]
