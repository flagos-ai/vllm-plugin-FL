# Copyright (c) 2026 BAAI. All rights reserved.
"""OOT VocabParallelEmbedding routed through unified FL dispatch."""

from __future__ import annotations

import torch
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.platforms import current_platform

from vllm_fl.dispatch import CachedOp

_embedding = CachedOp("embedding")


class VocabParallelEmbeddingFL(VocabParallelEmbedding):
    def forward(self, input_):
        # On MUSA, for TP=1 and an unquantized embedding table, vLLM's native
        # path is F.embedding(input_.long(), weight). Route that case through
        # the unified dispatcher so FlagGems or the reference backend can serve
        # it; other platforms, TP>1, quantized tables, non-integer indices, and
        # tables exceeding the int32 offset range keep upstream behavior.
        if (
            current_platform.device_type == "musa"
            and self.tp_size == 1
            and isinstance(self.quant_method, UnquantizedEmbeddingMethod)
            and isinstance(input_, torch.Tensor)
            # Keep int32 indices on the native fused cast+embedding path (the
            # shape produced by Qwen3 on MUSA); int64 indices still use the
            # unified FlagGems dispatcher.
            and input_.dtype == torch.int64
            and self.weight.numel() <= 2**31 - 1
        ):
            return _embedding(self, input_)
        return super().forward(input_)


__all__ = ["VocabParallelEmbeddingFL"]
