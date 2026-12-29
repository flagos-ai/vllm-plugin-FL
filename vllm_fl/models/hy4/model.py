# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only HY4 model for vLLM serving."""

from __future__ import annotations

import typing
from collections.abc import Callable, Iterable
from itertools import islice

import torch
import torch.nn.functional as F
from torch import nn

import vllm.model_executor.layers.fused_moe as fused_moe_layers
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.model_executor.layers.activation import SiluAndMul

try:
    from vllm.model_executor.layers.fused_moe import (
        fused_moe_make_expert_params_mapping,
    )
except ImportError:  # vLLM variants without the legacy mapping helper
    fused_moe_make_expert_params_mapping = None
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import MixtureOfExperts, SupportsPP
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    get_pp_missing_layer_names,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
    sequence_parallel_chunk,
)
from vllm.sequence import IntermediateTensors

from .attention import (
    HYV4MLAAttention,
    compute_skip_topk_layers,
    is_skip_topk_indexer_weight,
    validate_hy4_parallel_config,
)
from .compact915 import compact915_enabled, final_enabled
from .config import HYV4Config
from .coverage import HY4LoadCoverage
from .indexer import (
    IndexerWKLoader,
    quant_metadata_from_quant_config,
)
from .runtime import HY4RuntimePlan, prepare_hy4_runtime


def _hyv4_fp32_combine(routed: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
    """The MoE runner owns reduction; combine its outputs in FP32."""
    return routed.float() + shared.float()


def _make_hyv4_expert_params_mapping(
    model: nn.Module,
) -> list[tuple[str, str, int, str]]:
    """Build the vLLM routed-expert mapping, with a small legacy fallback.

    vLLM 0.24 exports ``fused_moe_make_expert_params_mapping``.  A few
    plugin images carry the same RoutedExperts ABI without re-exporting that
    helper, so keep the normal no-EPLB mapping local rather than making HY4
    import fail before model registration.  EPLB physical-to-logical expert
    remapping still requires the canonical helper and fails explicitly when
    it is unavailable.
    """
    num_experts = int(model.config.n_routed_experts)
    num_redundant_experts = int(getattr(model, "n_redundant_experts", 0))
    helper = fused_moe_make_expert_params_mapping
    if helper is not None:
        return list(
            helper(
                model,
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=num_experts,
                num_redundant_experts=num_redundant_experts,
            )
        )

    if num_redundant_experts:
        raise RuntimeError("HY4 EPLB loading requires vLLM's expert mapping helper")

    mapping = []
    for expert_id in range(num_experts):
        mapping.extend(
            [
                (
                    "experts.routed_experts.w13_",
                    f"experts.{expert_id}.gate_proj.",
                    expert_id,
                    "w1",
                ),
                (
                    "experts.routed_experts.w2_",
                    f"experts.{expert_id}.down_proj.",
                    expert_id,
                    "w2",
                ),
                (
                    "experts.routed_experts.w13_",
                    f"experts.{expert_id}.up_proj.",
                    expert_id,
                    "w3",
                ),
            ]
        )
    return mapping


def _fixed_hc(streams: torch.Tensor) -> bool:
    return (
        streams.is_cuda
        and 1 <= streams.shape[0] <= 2048
        and streams.shape[1:] == (4, 6144)
        and streams.dtype == torch.bfloat16
        and not torch.is_grad_enabled()
        and final_enabled()
    )


def _bounded_hc(streams: torch.Tensor) -> bool:
    return streams.shape[0] > 64 and _fixed_hc(streams)


def _hc_scale_gates(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if (
        x.is_cuda
        and x.dtype == scale.dtype == torch.float32
        and x.device == scale.device
        and x.ndim == 2
        and 1 <= x.shape[0] <= 2048
        and x.shape[1] in (4, 8)
        and x.stride(1) == 1
        and (scale.ndim == 0 or scale.shape == (x.shape[0], 1))
        and not torch.is_grad_enabled()
        and final_enabled()
    ):
        from .c550.ihc_scale import scale_gates

        return scale_gates(x, scale)
    return x * scale


def _hc_project(
    streams: torch.Tensor, weight: torch.Tensor, eps: float, bounded: bool
) -> torch.Tensor:
    if bounded:
        from vllm.v1.worker.workspace import (
            current_workspace_manager,
            is_workspace_manager_initialized,
        )

        # Final does not use DBO. Projection finishes before attention or MoE
        # can borrow the same workspace. No view survives the normalization.
        if is_workspace_manager_initialized():
            shape = (streams.shape[0], 24576)
            (flat,) = current_workspace_manager().get_simultaneous(
                (shape, torch.float32)
            )
            if flat.device != streams.device:
                raise RuntimeError("HY4 projection workspace is on the wrong device")
            flat.view_as(streams).copy_(streams)
        else:
            flat = streams.flatten(1).float(memory_format=torch.contiguous_format)
        projection = F.linear(flat, weight)
        norm = torch.rsqrt(flat.square_().mean(dim=-1, keepdim=True) + eps)
        return _hc_scale_gates(projection, norm)
    flat = streams.flatten(1).float()
    norm = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + eps)
    if (
        1 <= streams.shape[0] <= 64
        and weight.shape == (8, 24576)
        and flat.is_cuda
        and not torch.is_grad_enabled()
        and final_enabled()
    ):
        from .c550.ihc_gate import decode_gate

        return _hc_scale_gates(decode_gate(flat, weight), norm)
    return _hc_scale_gates(F.linear(flat, weight), norm)


def _hc_collapse(read: torch.Tensor, streams: torch.Tensor) -> torch.Tensor:
    if (
        _fixed_hc(streams)
        and read.shape == streams.shape[:2]
        and read.device == streams.device
        and read.dtype == torch.float32
    ):
        from .c550.ihc_scale import collapse_streams

        return collapse_streams(streams, read)
    return (read.unsqueeze(-1) * streams.float()).sum(dim=1)


class HYV4HyperConnection(nn.Module):
    """Four identity residual streams with token-dependent read/write gates."""

    def __init__(self, config: HYV4Config) -> None:
        super().__init__()
        self.num_streams = config.hc_mult
        width = config.hc_mult * config.hidden_size
        self.hc_fn = nn.Parameter(
            torch.empty(2 * config.hc_mult, width, dtype=torch.float32)
        )
        self.hc_base = nn.Parameter(
            torch.empty(2 * config.hc_mult, dtype=torch.float32)
        )
        self.hc_scale = nn.Parameter(torch.empty(2, dtype=torch.float32))
        self.magnitude = float(config.hc_magnitude)
        self.hc_eps = float(config.hc_eps)
        self.normalize_eps = float(config.rms_norm_eps)

    def read(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Collapse streams and return the write gates for the branch output."""
        gates = _hc_project(
            streams, self.hc_fn, self.normalize_eps, _bounded_hc(streams)
        )
        read, write = gates.split(self.num_streams, dim=-1)
        read = torch.sigmoid(
            _hc_scale_gates(read, self.hc_scale[0]) + self.hc_base[: self.num_streams]
        )
        write = self.magnitude * torch.sigmoid(
            _hc_scale_gates(write, self.hc_scale[1]) + self.hc_base[self.num_streams :]
        )
        read = read + self.hc_eps
        write = write + self.hc_eps
        collapsed = _hc_collapse(read, streams)
        return collapsed.to(streams.dtype), write

    @staticmethod
    def write(
        streams: torch.Tensor,
        delta: torch.Tensor,
        write: torch.Tensor,
    ) -> torch.Tensor:
        """Write one branch result into all identity residual streams."""
        if (
            _fixed_hc(streams)
            and delta.dtype == torch.bfloat16
            and delta.shape == (streams.shape[0], 6144)
            and write.shape == streams.shape[:2]
            and write.dtype == torch.float32
            and streams.device == delta.device == write.device
        ):
            from .c550.ihc_scale import write_streams

            return write_streams(streams, delta, write)
        return (
            streams.float() + write.float().unsqueeze(-1) * delta.float().unsqueeze(1)
        ).to(delta.dtype)


class HYV4HyperLayer(nn.Module):
    """Checkpoint-compatible wrapper around a pre-branch hyper-connection."""

    def __init__(self, config: HYV4Config) -> None:
        super().__init__()
        self.hc_pre = HYV4HyperConnection(config)


class HYV4HyperHead(nn.Module):
    """Collapse the four final residual streams before the final RMSNorm."""

    def __init__(self, config: HYV4Config) -> None:
        super().__init__()
        self.num_streams = config.hc_mult
        width = config.hc_mult * config.hidden_size
        self.hc_head_fn = nn.Parameter(
            torch.empty(config.hc_mult, width, dtype=torch.float32)
        )
        self.hc_head_base = nn.Parameter(
            torch.empty(config.hc_mult, dtype=torch.float32)
        )
        self.hc_head_scale = nn.Parameter(torch.empty((), dtype=torch.float32))
        self.hc_eps = float(config.hc_eps)
        self.normalize_eps = float(config.rms_norm_eps)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        gates = _hc_project(
            streams, self.hc_head_fn, self.normalize_eps, _bounded_hc(streams)
        )
        read = (
            torch.sigmoid(
                _hc_scale_gates(gates, self.hc_head_scale) + self.hc_head_base
            )
            + self.hc_eps
        )
        hidden = _hc_collapse(read, streams)
        return hidden.to(streams.dtype)


class HYV4DenseMLP(nn.Module):
    """Tensor-parallel unclamped SwiGLU used by dense and shared branches."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        disable_tp: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            disable_tp=disable_tp,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            disable_tp=disable_tp,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported."
            )
        self.act_fn = SiluAndMul()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(hidden_states)
        if final_enabled() and not self.training and not torch.is_grad_enabled():
            from vllm.distributed import tensor_model_parallel_all_reduce

            from vllm_fl.quantization.w8a8.linear import FLW8A8DynamicLinearKernel

            down = self.down_proj
            kernel = getattr(getattr(down, "scheme", None), "kernel", None)
            if (
                type(down) is RowParallelLinear
                and type(kernel) is FLW8A8DynamicLinearKernel
                and down.input_is_parallel
                and down.bias is None
                and not any(
                    layer._forward_hooks or layer._forward_pre_hooks
                    for layer in (down, self.act_fn)
                )
                and not nn.modules.module._global_forward_hooks
                and not nn.modules.module._global_forward_pre_hooks
            ):
                out = kernel.try_swiglu_down(down, gate_up)
                if out is not None:
                    if down.reduce_results and down.tp_size > 1:
                        return tensor_model_parallel_all_reduce(out)
                    return out
        hidden_states = self.act_fn(gate_up)
        hidden_states, _ = self.down_proj(hidden_states)
        return hidden_states


class HYV4MoE(nn.Module):
    """HY4 no-aux sigmoid routed experts plus one shared expert."""

    def __init__(
        self,
        config: HYV4Config,
        vllm_config: VllmConfig,
        prefix: str,
    ) -> None:
        super().__init__()
        parallel_config = vllm_config.parallel_config
        quant_config = vllm_config.quant_config
        self.is_sequence_parallel = bool(parallel_config.use_sequence_parallel_moe)
        if config.hidden_act != "silu":
            raise ValueError("HY4 currently supports only the silu activation")

        self.gate = fused_moe_layers.GateLinear(
            config.hidden_size,
            config.n_routed_experts,
            out_dtype=torch.float32,
            params_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )
        # The SM90 DSV3 router kernel selected by vLLM for H=6144/E=256
        # requires BF16 weights. HY4 stores and evaluates the router in FP32,
        # so keep this model on GateLinear's FP32 F.linear fallback instead.
        self.gate.allow_dsv3_router_gemm = False
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32)
        )
        self.shared_experts = HYV4DenseMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            # Non-SP shared projection retains its BF16 row reduction;
            # SP projects replicated weights and combines local token chunks.
            reduce_results=not self.is_sequence_parallel,
            disable_tp=self.is_sequence_parallel,
            prefix=f"{prefix}.shared_experts",
        )
        eplb_config = parallel_config.eplb_config
        self.n_redundant_experts = eplb_config.num_redundant_experts
        self.n_logical_experts = config.n_routed_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_routed_experts = config.n_routed_experts
        self.n_shared_experts = config.n_shared_experts

        self.experts = fused_moe_layers.FusedMoE(
            gate=self.gate,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            use_grouped_topk=True,
            num_expert_group=config.n_group,
            topk_group=config.topk_group,
            prefix=f"{prefix}.experts",
            scoring_func=config.scoring_func,
            routed_scaling_factor=config.routed_scaling_factor,
            swiglu_limit=config.swiglu_limit,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            apply_routed_scale_to_output=False,
            enable_eplb=parallel_config.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            router_logits_dtype=torch.float32,
            is_sequence_parallel=self.is_sequence_parallel,
        )
        self.n_local_physical_experts = self.experts.routed_experts.local_num_experts

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, shape[-1])
        num_tokens = hidden_states.shape[0]
        output_dtype = hidden_states.dtype
        if self.is_sequence_parallel:
            # Keep token ownership aligned between routed and shared branches;
            # the gather below restores the original token order.
            hidden_states = sequence_parallel_chunk(hidden_states)

        if self.experts.is_internal_router:
            routed = self.experts(
                hidden_states=hidden_states,
                router_logits=hidden_states,
            )
        else:
            router_logits, _ = self.gate(hidden_states)
            routed = self.experts(
                hidden_states=hidden_states,
                router_logits=router_logits,
            )
        shared = self.shared_experts(hidden_states)
        # FusedMoE and the non-SP shared projection already own their reductions.
        # SP combines local token chunks before the existing all-gather below.
        combined = _hyv4_fp32_combine(routed, shared)
        if self.is_sequence_parallel:
            combined = tensor_model_parallel_all_gather(combined, 0)
            combined = combined[:num_tokens]
        combined = combined.to(output_dtype)
        return combined.view(shape)


class HYV4Attention(HYV4MLAAttention):
    """HY4 compressed MLA plus DSA indexer, gate, and learnable sink."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: HYV4Config,
        layer_idx: int,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None,
        runtime_plan: HY4RuntimePlan,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            config=config,
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            max_position_embeddings=config.max_position_embeddings,
            cache_config=vllm_config.cache_config,
            quant_config=vllm_config.quant_config,
            prefix=prefix,
            topk_indices_buffer=topk_indices_buffer,
            layer_idx=layer_idx,
            runtime_plan=runtime_plan,
        )


class HYV4DecoderLayer(nn.Module):
    """One HY4 attention/MLP block operating on four residual streams."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        topk_indices_buffer: torch.Tensor | None,
        runtime_plan: HY4RuntimePlan,
    ) -> None:
        super().__init__()
        config = typing.cast(HYV4Config, vllm_config.model_config.hf_config)
        layer_idx = int(prefix.rsplit(".", 1)[-1])
        self.hc_attn_layer = HYV4HyperLayer(config)
        self.self_attn = HYV4Attention(
            vllm_config,
            config,
            layer_idx,
            f"{prefix}.self_attn",
            topk_indices_buffer,
            runtime_plan,
        )
        self.hc_mlp_layer = HYV4HyperLayer(config)
        if config.mlp_layer_types[layer_idx] == "sparse":
            self.mlp = HYV4MoE(config, vllm_config, f"{prefix}.mlp")
        else:
            self.mlp = HYV4DenseMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
            )
        self.input_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )

    def forward(
        self,
        positions: torch.Tensor,
        streams: torch.Tensor,
    ) -> torch.Tensor:
        hidden, write = self.hc_attn_layer.hc_pre.read(streams)
        hidden = self.input_layernorm(hidden)
        hidden = self.self_attn(positions, hidden)
        streams = self.hc_attn_layer.hc_pre.write(streams, hidden, write)
        del hidden, write

        hidden, write = self.hc_mlp_layer.hc_pre.read(streams)
        hidden = self.post_attention_layernorm(hidden)
        hidden = self.mlp(hidden)
        streams = self.hc_mlp_layer.hc_pre.write(streams, hidden, write)
        return streams


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class HYV4Model(nn.Module):
    """HY4 decoder backbone."""

    fall_back_to_pt_during_load = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = typing.cast(HYV4Config, vllm_config.model_config.hf_config)
        self.config = config
        self.pp_topk_handoff = compact915_enabled(vllm_config)
        validate_hy4_parallel_config(
            config,
            vllm_config.parallel_config.pipeline_parallel_size,
            topk_handoff=self.pp_topk_handoff,
        )
        self.runtime_plan = prepare_hy4_runtime(vllm_config)
        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
            device=vllm_config.device_config.device,
        )

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: HYV4DecoderLayer(
                vllm_config,
                prefix,
                self.topk_indices_buffer,
                self.runtime_plan,
            ),
            prefix=f"{prefix}.layers",
        )
        if get_pp_group().is_last_rank:
            self.hc_head = HYV4HyperHead(config)
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.hc_head = PPMissingLayer()
            self.norm = PPMissingLayer()
        if not self.pp_topk_handoff:
            self.make_empty_intermediate_tensors = (
                make_empty_intermediate_tensors_factory(
                    ["streams"], config.hc_mult * config.hidden_size
                )
            )

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        topk = self.topk_indices_buffer
        if batch_size > topk.shape[0] or topk.device != device:
            raise ValueError("HY4 PP graph inputs must fit the local top-k buffer")
        streams = torch.zeros(
            (batch_size, self.config.hc_mult * self.config.hidden_size),
            dtype=dtype,
            device=device,
        )
        return IntermediateTensors({"streams": streams, "hy4_topk": topk[:batch_size]})

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if (
            final_enabled()
            and input_ids.is_cuda
            and input_ids.is_contiguous()
            and input_ids.numel()
        ):
            from vllm.distributed import tensor_model_parallel_all_reduce
            from vllm.model_executor.layers.vocab_parallel_embedding import (
                UnquantizedEmbeddingMethod,
            )

            from .c550.rows import lookup

            emb = self.embed_tokens
            if (
                type(emb) is VocabParallelEmbedding
                and emb.tp_size > 1
                and type(emb.quant_method) is UnquantizedEmbeddingMethod
                and input_ids.dtype in (torch.int32, torch.int64)
                and emb.weight.dtype == torch.bfloat16
                and emb.weight.ndim == 2
                and emb.weight.device == input_ids.device
                and emb.weight.stride(1) == 1
                and not emb._forward_hooks
                and not emb._forward_pre_hooks
                and not nn.modules.module._global_forward_hooks
                and not nn.modules.module._global_forward_pre_hooks
            ):
                return tensor_model_parallel_all_reduce(
                    lookup(emb.weight, input_ids, emb.shard_indices)
                )
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is None:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                inputs_embeds = self.embed_input_ids(input_ids)
            streams = inputs_embeds.unsqueeze(1).expand(
                -1,
                self.config.hc_mult,
                -1,
            )
        else:
            if intermediate_tensors is None:
                raise ValueError("pipeline rank requires intermediate tensors")
            streams = intermediate_tensors["streams"].view(
                -1,
                self.config.hc_mult,
                self.config.hidden_size,
            )
            if self.pp_topk_handoff:
                self.topk_indices_buffer[: streams.shape[0]].copy_(
                    intermediate_tensors["hy4_topk"]
                )

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            streams = layer(positions, streams)

        if not get_pp_group().is_last_rank:
            tensors = {"streams": streams.flatten(1)}
            if self.pp_topk_handoff:
                # The blocking PP send keeps this view alive until it is sent.
                tensors["hy4_topk"] = self.topk_indices_buffer[: streams.shape[0]]
            return IntermediateTensors(tensors)
        hidden_states = self.hc_head(streams)
        return self.norm(hidden_states)


class HYV4LogitsProcessor(LogitsProcessor):
    """Compute the excluded HY4 language head in FP32 when configured."""

    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor | None:
        hidden_states = hidden_states.to(lm_head.weight.dtype)
        logits = lm_head.quant_method.apply(
            lm_head,
            hidden_states,
            bias=embedding_bias,
        )
        logits = self._gather_logits(logits)
        if logits is not None:
            logits = logits[..., : self.org_vocab_size]
        return logits


class HYV4MixtureOfExperts(MixtureOfExperts):
    """Expose HY4 expert metadata to vLLM EPLB infrastructure."""

    moe_mlp_layers: list[HYV4MoE]

    def extract_moe_parameters(self, example_moe: HYV4MoE | None) -> None:
        if example_moe is None:
            self.num_moe_layers = 0
            self.num_expert_groups = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_shared_experts = 0
            self.num_redundant_experts = 0
            return
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_shared_experts = example_moe.n_shared_experts
        self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        if self.num_local_physical_experts != num_local_physical_experts:
            raise ValueError("HY4 local expert count changed unexpectedly")
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_physical_experts = num_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.routed_experts.update_expert_map()


class HYV4ForCausalLM(
    nn.Module,
    SupportsPP,
    HYV4MixtureOfExperts,
):
    """Native vLLM causal language model for the HY4 preview checkpoint."""

    # HY4 preview is a text-only checkpoint family: no released variant ships a
    # vision tower, image processor, or image-token id.  Pin the capability
    # flag so vLLM 0.24's registry classifies HY4 as text-only and rejects
    # multimodal requests instead of silently dropping image inputs.
    supports_multimodal = False

    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = typing.cast(HYV4Config, vllm_config.model_config.hf_config)
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.model = HYV4Model(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )
        if get_pp_group().is_last_rank:
            lm_head_dtype = (
                torch.float32
                if config.enable_lm_head_fp32
                else vllm_config.model_config.dtype
            )
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                params_dtype=lm_head_dtype,
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = HYV4LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        self.expert_weights = []
        self.num_expert_groups = 1
        self.moe_mlp_layers = []
        self.moe_layers = []
        example_moe = None
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            if isinstance(layer.mlp, HYV4MoE):
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts.routed_experts)
        self.num_moe_layers = len(self.moe_layers)
        self.extract_moe_parameters(example_moe)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
        )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    @staticmethod
    def _packed_expert_target(name: str) -> tuple[str, bool] | None:
        gate_up_name = ".mlp.experts.gate_up_proj"
        down_name = ".mlp.experts.down_proj"
        if gate_up_name in name:
            return (
                name.replace(
                    gate_up_name,
                    ".mlp.experts.routed_experts.w13_weight",
                ),
                True,
            )
        if down_name in name:
            return (
                name.replace(
                    down_name,
                    ".mlp.experts.routed_experts.w2_weight",
                ),
                False,
            )
        return None

    def _load_all_experts(
        self,
        name: str,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        shard_id: str,
        num_experts: int,
        coverage: HY4LoadCoverage,
    ) -> bool:
        loader = typing.cast(Callable[..., bool], param.weight_loader)
        loaded_any = False
        expert_ids = getattr(self, "_hy4_local_expert_ids", range(num_experts))
        if loaded_weight.shape[0] != len(expert_ids):
            raise ValueError(
                f"HY4 packed expert leading dimension {loaded_weight.shape[0]} "
                f"does not match {len(expert_ids)} selected experts for {name}"
            )
        for loaded_expert_id, expert_id in enumerate(expert_ids):
            accepted = loader(
                param,
                loaded_weight[loaded_expert_id],
                name,
                shard_id=shard_id,
                expert_id=expert_id,
                return_success=True,
            )
            if accepted:
                coverage.record(name, shard_id, expert_id)
                loaded_any = True
        return loaded_any

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> set[str]:
        """Load HY4 split or packed expert weights and their quant scales."""
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        coverage = HY4LoadCoverage(self, params_dict)
        stacked_mapping = [
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            ("wk_weights_proj", "wk", 0),
            ("wk_weights_proj", "weights_proj", 1),
        ]
        # W8A8 HY4 checkpoints store each routed expert as three independent
        # tensors (``experts.<id>.{gate,up,down}_proj``), with a matching
        # ``.weight_scale`` tensor.  RoutedExperts exposes those tensors as
        # packed ``w13_{weight,weight_scale}``/``w2_{weight,weight_scale}``
        # parameters, so use vLLM's canonical mapping for both data kinds.
        # Keep all candidates per source name for EPLB configurations that
        # map more than one physical expert to the same logical checkpoint
        # expert.
        split_expert_mapping: dict[str, list[tuple[str, int, str]]] = {}
        for (
            param_name,
            weight_name,
            expert_id,
            shard_id,
        ) in _make_hyv4_expert_params_mapping(self):
            split_expert_mapping.setdefault(weight_name, []).append(
                (param_name, expert_id, shard_id)
            )
        pp_missing_layer_names = get_pp_missing_layer_names(self)
        indexer_wk_loader = IndexerWKLoader(
            params_dict,
            pp_missing_layer_names,
            quant_metadata_from_quant_config(self.quant_config),
        )
        skip_topk_layers = compute_skip_topk_layers(self.config)
        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        local_heads = self.config.num_attention_heads // tp_size

        for name, loaded_weight in weights:
            if name.startswith("model.mtp_layers."):
                continue
            if "rotary_emb.inv_freq" in name:
                continue
            if is_skip_topk_indexer_weight(name, skip_topk_layers):
                continue
            if indexer_wk_loader.consume(name, loaded_weight):
                continue

            # The W8A8 export uses split per-expert names.  Match the
            # ``experts.<id>.<projection>.`` part without treating shared
            # experts (``shared_experts``) as routed experts.  Scales must go
            # through the same weight loader as weights so channel-wise TP
            # sharding is preserved.
            split_mapping = None
            if ".experts." in name:
                parts = name.split(".")
                try:
                    experts_index = parts.index("experts")
                    expert_id = int(parts[experts_index + 1])
                    projection = parts[experts_index + 2]
                except (ValueError, IndexError):
                    pass
                else:
                    source_name = f"experts.{expert_id}.{projection}."
                    split_mapping = split_expert_mapping.get(source_name)
            if split_mapping is not None:
                mapped = False
                for target_name, expert_id, shard_id in split_mapping:
                    mapped_name = name.replace(source_name, target_name, 1)
                    if is_pp_missing_parameter(mapped_name, self):
                        continue
                    param = params_dict.get(mapped_name)
                    if param is None:
                        continue
                    loader = typing.cast(Callable[..., bool], param.weight_loader)
                    if loader(
                        param,
                        loaded_weight,
                        mapped_name,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    ):
                        loaded_params.add(mapped_name)
                        coverage.record(mapped_name, shard_id, expert_id)
                        mapped = True
                # An expert not owned by this EP rank is still a recognized
                # checkpoint tensor; do not let it fall through to the
                # generic unexpected-parameter error.
                if split_mapping or mapped:
                    continue

            if name.endswith("learnable_sink_param"):
                start = tp_rank * local_heads
                loaded_weight = loaded_weight.narrow(0, start, local_heads)

            packed_expert = self._packed_expert_target(name)
            if packed_expert is not None:
                mapped, is_gate_up = packed_expert
                if is_pp_missing_parameter(mapped, self):
                    continue
                if mapped not in params_dict:
                    raise ValueError(
                        f"HY4 packed expert tensor has no destination: {name} "
                        f"-> {mapped}"
                    )
                param = params_dict[mapped]
                if is_gate_up:
                    gate, up = loaded_weight.chunk(2, dim=-2)
                    loaded_gate = self._load_all_experts(
                        mapped,
                        param,
                        gate,
                        "w1",
                        self.config.n_routed_experts,
                        coverage,
                    )
                    loaded_up = self._load_all_experts(
                        mapped,
                        param,
                        up,
                        "w3",
                        self.config.n_routed_experts,
                        coverage,
                    )
                    loaded = loaded_gate or loaded_up
                else:
                    loaded = self._load_all_experts(
                        mapped,
                        param,
                        loaded_weight,
                        "w2",
                        self.config.n_routed_experts,
                        coverage,
                    )
                if not loaded:
                    raise ValueError(f"No local HY4 expert accepted {name}")
                loaded_params.add(mapped)
                continue

            mapped_stacked = False
            for param_name, weight_name, shard_id in stacked_mapping:
                if weight_name not in name or "mlp.experts" in name:
                    continue
                if weight_name in ("wk", "weights_proj") and ".indexer." not in name:
                    continue
                mapped = name.replace(weight_name, param_name)
                if is_pp_missing_parameter(mapped, self):
                    mapped_stacked = True
                    break
                if mapped not in params_dict:
                    continue
                param = params_dict[mapped]
                param.weight_loader(param, loaded_weight, shard_id)
                coverage.record(mapped, shard_id)
                loaded_params.add(mapped)
                mapped_stacked = True
                break
            if mapped_stacked:
                continue

            if is_pp_missing_parameter(name, self):
                continue
            if name not in params_dict:
                raise ValueError(f"Unexpected HY4 checkpoint parameter: {name}")
            param = params_dict[name]
            full_components = coverage.full_tensor_components(
                name, param, loaded_weight, tp_size
            )
            loader = getattr(param, "weight_loader", default_weight_loader)
            loader(param, loaded_weight)
            coverage.loaded.update(full_components)
            loaded_params.add(name)

        wk_loaded = indexer_wk_loader.finish()
        loaded_params.update(wk_loaded)
        for name in wk_loaded:
            coverage.record(name, 0)
        coverage.finish()

        runtime_attention_scales = (
            ".self_attn.attn.q_scale",
            ".self_attn.attn.k_scale",
            ".self_attn.attn.v_scale",
            ".self_attn.attn.prob_scale",
            ".self_attn.mla_attn.q_scale",
            ".self_attn.mla_attn.k_scale",
            ".self_attn.mla_attn.v_scale",
            ".self_attn.mla_attn.prob_scale",
        )
        missing = sorted(
            name
            for name in set(params_dict).difference(loaded_params)
            if not name.endswith(runtime_attention_scales)
        )
        if missing:
            preview = ", ".join(missing[:20])
            suffix = " ..." if len(missing) > 20 else ""
            raise ValueError(
                f"HY4 checkpoint coverage failed: {len(missing)} model "
                f"parameters were not loaded: {preview}{suffix}"
            )
        return loaded_params


__all__ = ["HYV4ForCausalLM"]
