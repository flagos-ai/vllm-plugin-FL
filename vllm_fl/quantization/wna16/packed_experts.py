"""Load and execute rank-local packed GPTQ and AWQ experts."""

from functools import partial

import torch

from vllm.model_executor.layers.fused_moe.fused_moe import try_get_optimal_moe_config
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.triton_utils import tl

from .packed import local_tensor, prepare_expert, supports_grouped_shard
from vllm_fl.dispatch import resolve_op


def _apply_grouped(
    x,
    topk_weights,
    topk_ids,
    w13,
    w2,
    scales13,
    scales2,
    zeros13,
    zeros2,
    *,
    bits,
    project,
    align,
    silu_and_mul,
    moe_sum,
):
    topk = topk_ids.shape[1]
    block_shape = [0, 128]
    config_dtype = "int4_w4a16" if bits == 4 else "int8_w8a16"
    output = torch.empty_like(x)
    # Bound the intermediate activations by the number of routed tokens.
    chunk = 16384 // topk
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


class PackedWNA16Experts(FusedMoEMethodBase):
    """Load rank-local WNA16 experts and execute the selected weight layout."""

    def __init__(self, moe, *, bits: int, execute, awq_method=None):
        super().__init__(moe)
        self.bits = bits
        self.execute = execute
        self.awq_method = awq_method

    @classmethod
    def select(cls, layer, bits, awq_method=None):
        if not cls.supports_layer(layer):
            return None
        gemm = resolve_op("fused_moe_wna16")
        execute = partial(
            _apply_grouped,
            bits=bits,
            project=gemm,
            align=resolve_op("moe_align_block_size"),
            silu_and_mul=resolve_op("silu_and_mul"),
            moe_sum=resolve_op("moe_sum"),
        )
        return cls(layer.moe_config, bits=bits, execute=execute, awq_method=awq_method)

    @classmethod
    def supports_layer(cls, layer):
        moe = layer.moe_config
        return (
            (moe.num_experts, moe.hidden_dim, moe.intermediate_size) == (256, 2048, 512)
            and supports_grouped_shard(moe.intermediate_size, moe.tp_size)
            and moe.ep_size == 1
            and moe.activation.value == "silu"
            and not moe.has_bias
            and not moe.is_lora_enabled
            and not layer.apply_router_weight_on_input
            and moe.in_dtype in (torch.bfloat16, torch.float16)
        )

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **attrs,
    ):
        if self.awq_method is not None:
            return self.awq_method.create_weights(
                layer,
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                params_dtype,
                **attrs,
            )
        i, h = intermediate_size_per_partition, hidden_size
        tp = self.moe.tp_size
        if (
            self.moe.ep_size != 1
            or i % 128
            or (h, i * tp, num_experts) != (2048, 512, 256)
            or self.moe.activation.value != "silu"
            or layer.apply_router_weight_on_input
        ):
            raise ValueError(
                "Unsupported local expert dimensions, TP layout, activation, or routing weights"
            )
        self.loaded = set()

        def load(param, value, weight_name, shard_id, expert_id, return_success=False):
            field = weight_name.rsplit(".", 1)[1].split("_", 1)[1]
            key = (expert_id, shard_id, field)
            if (
                not 0 <= expert_id < num_experts
                or shard_id not in ("w1", "w2", "w3")
                or key in self.loaded
            ):
                raise ValueError(f"Unexpected expert tensor {key}")
            tensor = local_tensor(
                value, field, shard_id, self.moe.tp_rank, tp, self.bits
            )
            if tensor is not None:
                dest = param.data[expert_id]
                if shard_id != "w2":
                    dest = dest.narrow(0, i if shard_id == "w3" else 0, i)
                dest.copy_(tensor)
            self.loaded.add(key)
            return True if return_success else None

        for prefix, n, width in (("w13", 2 * i, h), ("w2", h, i)):
            for field, shape, dtype in (
                ("qweight", (num_experts, n, width * self.bits // 8), torch.uint8),
                ("scales", (num_experts, n, width // 128), params_dtype),
                ("g_idx", (0,), torch.int32),
                ("qzeros", (0,), torch.int32),
            ):
                with torch.inference_mode(False):
                    param = torch.nn.Parameter(
                        torch.empty(shape, dtype=dtype), requires_grad=False
                    )
                param.weight_loader = load
                layer.register_parameter(f"{prefix}_{field}", param)

    def process_weights_after_loading(self, layer):
        if self.awq_method is not None:
            return self.awq_method.process_weights_after_loading(layer)
        if len(self.loaded) != 256 * 3 * 4:
            raise ValueError("Incomplete expert checkpoint")
        self.loaded.clear()

    def get_fused_moe_quant_config(self, layer):
        if self.awq_method is not None:
            return self.awq_method.get_fused_moe_quant_config(layer)
        return None

    def apply(
        self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
    ):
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


class PackedWNA16ActOrderExperts(PackedWNA16Experts):
    """Load expert permutations and reorder routed activations per expert."""

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **attrs,
    ):
        h, i, e = hidden_size, intermediate_size_per_partition, num_experts
        tp = self.moe.tp_size
        if (
            (e, h, i * tp) != (256, 2048, 512)
            or i % 128
            or self.moe.ep_size != 1
            or layer.apply_router_weight_on_input
            or getattr(self.moe.activation, "value", self.moe.activation) != "silu"
            or params_dtype not in (torch.bfloat16, torch.float16)
        ):
            raise ValueError(
                "Unsupported act-order expert dimensions, TP layout, activation, routing weights, or dtype"
            )
        self.loaded = set()
        self.pending = {}
        self.dtype = params_dtype
        with torch.inference_mode(False):
            for name, shape, dtype in (
                ("order", (e, h), torch.int32),
                ("packed13", (e, 2 * i, h * self.bits // 8), torch.uint8),
                ("packed2", (e, h, i * self.bits // 8), torch.uint8),
                ("scale13", (e, 2 * i, h // 128), params_dtype),
                ("scale2", (e, h, i // 128), params_dtype),
            ):
                layer.register_buffer(
                    name, torch.empty(shape, dtype=dtype), persistent=False
                )

        def load(param, value, weight_name, shard_id, expert_id, return_success=False):
            field = weight_name.rsplit(".", 1)[1].split("_", 1)[1]
            if (
                not 0 <= expert_id < e
                or expert_id in self.loaded
                or shard_id not in ("w1", "w2", "w3")
            ):
                raise ValueError(f"Unexpected expert tensor {expert_id} {weight_name}")
            expert = self.pending.setdefault(
                expert_id, {s: {} for s in ("w1", "w2", "w3")}
            )
            if field in expert[shard_id]:
                raise ValueError(
                    f"Duplicate expert tensor {expert_id} {shard_id} {field}"
                )
            expert[shard_id][field] = value
            if all(len(branch) == 4 for branch in expert.values()):
                packed = prepare_expert(
                    expert, self.moe.tp_rank, tp, self.dtype, self.bits
                )
                banks = (
                    layer.order,
                    layer.packed13,
                    layer.packed2,
                    layer.scale13,
                    layer.scale2,
                )
                for bank, shard in zip(banks, packed):
                    bank[expert_id].copy_(shard)
                self.loaded.add(expert_id)
                del self.pending[expert_id]
            return True if return_success else None

        for prefix in ("w13", "w2"):
            for field in ("qweight", "qzeros", "scales", "g_idx"):
                param = torch.nn.Parameter(torch.empty(0), requires_grad=False)
                param.weight_loader = load
                layer.register_parameter(f"{prefix}_{field}", param)

    def process_weights_after_loading(self, layer):
        if self.pending or self.loaded != set(range(layer.order.shape[0])):
            raise ValueError("Incomplete packed expert bank")

    def apply(
        self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
    ):
        output = torch.empty_like(x)
        topk = topk_ids.shape[1]
        # Bound temporary gathered activations and route-specific input indices.
        chunk = min(1024, 16384 // topk)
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
    "PackedWNA16Experts",
    "PackedWNA16ActOrderExperts",
]
