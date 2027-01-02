# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

"""vLLM MiniMax model bindings for packed BF16 sparse attention."""

from dataclasses import replace

import torch

from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.models.minimax_m3.common.indexer import MiniMaxM3IndexerCache
from vllm.models.minimax_m3.common.sparse_attention import (
    MiniMaxM3SparseBackend,
    MiniMaxM3SparseTritonImpl,
)
from vllm.models.minimax_m3.nvidia.model import MiniMaxM3SparseAttention


class AscendMiniMaxSparseBackend(MiniMaxM3SparseBackend):
    @classmethod
    def supported_kv_cache_layouts(cls):
        from vllm.v1.kv_cache_layout import KVCacheLayout

        return (KVCacheLayout.LBHNC,)

    @classmethod
    def customize_spec(cls, spec):
        # Pack all K/V heads of one token into a single physical record.
        return replace(
            spec,
            num_head_slots=1,
            state_content_bytes=(
                spec.num_kv_heads
                * (spec.head_size + spec.head_size_v)
                * spec.dtype.itemsize
            ),
        )


class AscendMiniMaxSparseAttention(MiniMaxM3SparseAttention):
    def bind_kv_cache(self, kv_cache):
        pages, slots, tokens, width = kv_cache.shape
        if (slots, tokens, width) != (1, 128, self.num_kv_heads * 2 * self.head_dim):
            raise ValueError("Unexpected MiniMax M3 packed main cache shape")
        self.kv_cache = kv_cache.view(
            pages, tokens, self.num_kv_heads, 2 * self.head_dim
        ).transpose(1, 2)


class AscendMiniMaxIndexerCache(MiniMaxM3IndexerCache):
    def get_kv_cache_spec(self, vllm_config):
        spec = super().get_kv_cache_spec(vllm_config)
        model = vllm_config.model_config
        heads = model.get_num_kv_heads(vllm_config.parallel_config)
        page_bytes = (
            spec.block_size * heads * 2 * model.get_head_size() * spec.dtype.itemsize
        )
        return replace(spec, page_size_padded=page_bytes)


def select_main_backend(
    *, topk_blocks, kv_cache_dtype, num_kv_heads, emits_sparse_block_table=False
):
    if kv_cache_dtype not in ("auto", "bfloat16") or emits_sparse_block_table:
        raise NotImplementedError("Ascend MiniMax M3 requires BF16 token top-k")
    return AscendMiniMaxSparseBackend, MiniMaxM3SparseTritonImpl


def gemma_norm_forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
    # Keep vLLM's FP32 weight offset and its single all-reduce in the caller.
    result = GemmaRMSNorm.forward_native(self, x, residual)
    if residual is None:
        return result
    normed, summed = result
    x.copy_(normed)
    residual.copy_(summed)
    return x, residual
