# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM v0.32.0 for FL operator dispatch.
"""GPU-resident Qwen4Exp position-learning enhancement layers."""

from copy import copy

import torch

from vllm.config import VllmConfig
from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_shard
from vllm.models.qwen4_exp.nvidia import ple_layer as upstream
from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLEGroupedNorm
from vllm.platforms import current_platform
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionBackend,
    PleShortConvAttentionMetadata,
    PleShortConvAttentionMetadataBuilder,
)
from vllm.v1.kv_cache_interface import MambaSpec

from .ops import ple_gate


class _AlignedPleMetadataBuilder(PleShortConvAttentionMetadataBuilder):
    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._prealigned_builder: PleShortConvAttentionMetadataBuilder | None = None
        if (
            vllm_config.cache_config.mamba_cache_mode == "align"
            and not self.use_spec_decode
            and not self.use_replayssm
        ):
            # The base Mamba builder accepts an already sliced table in "none"
            # mode. Keep a private config and share the original graph buffers.
            prealigned_builder = copy(self)
            prealigned_builder.vllm_config = copy(vllm_config)
            prealigned_builder.vllm_config.cache_config = copy(vllm_config.cache_config)
            prealigned_builder.vllm_config.cache_config.mamba_cache_mode = "none"
            self._prealigned_builder = prealigned_builder
            # The V2 Mamba state fills this slot with its per-group gather result.
            self.mamba_aligned_state_indices: torch.Tensor | None = None

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        **kwargs,
    ) -> PleShortConvAttentionMetadata:
        builder = self._prealigned_builder
        if builder is not None:
            indices = self.mamba_aligned_state_indices
            self.mamba_aligned_state_indices = None
            if indices is not None and indices.shape[0] == common_attn_metadata.num_reqs:
                metadata = common_attn_metadata.replace(block_table_tensor=indices)
                return PleShortConvAttentionMetadataBuilder.build(
                    builder, common_prefix_len, metadata, fast_build, **kwargs
                )
        return super().build(
            common_prefix_len, common_attn_metadata, fast_build, **kwargs
        )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> PleShortConvAttentionMetadata:
        if self._prealigned_builder is not None:
            self.mamba_aligned_state_indices = None
        return super().build_for_cudagraph_capture(common_attn_metadata)


class _AlignedPleBackend(PleShortConvAttentionBackend):
    @staticmethod
    def get_builder_cls() -> type[PleShortConvAttentionMetadataBuilder]:
        return _AlignedPleMetadataBuilder


class Qwen4ExpPLELayer(upstream.Qwen4ExpPLELayer):
    def get_attn_backend(self) -> type[PleShortConvAttentionBackend]:
        if current_platform.vendor_name == "thead":
            return _AlignedPleBackend
        return super().get_attn_backend()

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> torch.Tensor:
        input_ids = input_ids.reshape(-1)
        if (
            not self.use_sequence_parallel
            and input_ids.shape[0] != hidden_states.shape[0]
        ):
            raise ValueError(
                "PLE expects input_ids and hidden_states to have the same "
                f"token length, got {input_ids.shape[0]} and "
                f"{hidden_states.shape[0]}"
            )
        embeddings = self.ple_embedding(
            hidden_states,
            input_ids,
            query_start_loc,
            ngram_context,
        )
        assert embeddings.shape[0] == hidden_states.shape[0]
        embeddings = self._dequantize_embeddings(embeddings, hidden_states.dtype)
        kv, _ = self.kv_proj(embeddings)
        key, value = kv.split(self.kv_proj.output_sizes, dim=-1)
        gated_output, conv_input = ple_gate(
            key,
            value,
            hidden_states,
            self.norm_key.weight,
            self.norm_query.weight,
            self.norm_conv.weight,
            self.norm_key.eps,
        )
        if self.use_sequence_parallel:
            # Only convolution needs full tokens. Add residuals on local shards.
            conv_input = sp_all_gather(conv_input)[: input_ids.shape[0]]
            # Metadata may omit padding tokens or all tokens during profiling.
            conv_output = torch.zeros_like(conv_input)
            self._short_conv(conv_input, conv_output, outer_residual=None)
            gated_output.add_(sp_shard(conv_output))
            gated_output.add_(hidden_states)
        else:
            self._short_conv(conv_input, gated_output, hidden_states)
        return gated_output


__all__ = [
    "Qwen4ExpPLEGroupedNorm",
    "Qwen4ExpPLELayer",
]
