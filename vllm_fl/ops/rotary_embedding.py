# Copyright (c) 2025 BAAI. All rights reserved.

import torch

from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.platforms import current_platform

from vllm_fl.dispatch import CachedOp

_rotary_embedding = CachedOp("rotary_embedding")
_apply_rotary_emb = CachedOp("apply_rotary_emb")


def apply_rotary_emb_dispatch(
    self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Route vLLM's single-tensor RoPE through the FL backend policy."""
    return _apply_rotary_emb(self, x, cos, sin)


def apply_rotary_embedding(
    positions,
    query,
    key,
    head_size,
    cos_sin_cache,
    is_neox,
    *,
    rotary_dim=None,
    layer=None,
):
    """Apply dispatched RoPE to the rotary prefix of each head."""
    positions = positions.flatten()
    if rotary_dim is None:
        rotary_dim = cos_sin_cache.shape[-1]
        # The DSA indexer can pass just the rotary slice of each head.
        if query.ndim >= 3 and query.shape[-1] == rotary_dim:
            head_size = rotary_dim
    q = query.view(positions.numel(), -1, head_size)
    k = None if key is None else key.view(positions.numel(), -1, head_size)
    cos, sin = cos_sin_cache.chunk(2, dim=-1)
    q_rot, k_rot = _rotary_embedding(
        layer,
        q[..., :rotary_dim],
        None if k is None else k[..., :rotary_dim],
        cos,
        sin,
        positions,
        not is_neox,
        True,
    )
    if rotary_dim < head_size:
        q_rot = torch.cat((q_rot, q[..., rotary_dim:]), dim=-1)
        if k is not None:
            k_rot = torch.cat((k_rot, k[..., rotary_dim:]), dim=-1)
    return q_rot.reshape_as(query), None if k is None else k_rot.reshape_as(key)


class RotaryEmbeddingFL(RotaryEmbedding):
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        is_neox_style: bool,
        dtype: torch.dtype,
    ) -> None:
        super().__init__(
            head_size, rotary_dim, max_position_embeddings, base, is_neox_style, dtype
        )
        if current_platform.device_type == "npu":
            from vllm_fl.dispatch.backends.vendor.ascend.impl.rotary import (
                initialize_rotary_embedding_ascend,
            )

            initialize_rotary_embedding_ascend()

    def forward_oot(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        cos_sin_cache = self.cos_sin_cache.to(positions.device)
        # Follow upstream's compile-safe buffer handling, retaining FL's
        # device-only conversion and the existing cache dtype.
        if current_platform.device_type != "npu" or not torch.compiler.is_compiling():
            self.cos_sin_cache = cos_sin_cache
        return apply_rotary_embedding(
            positions, query, key, self.head_size, cos_sin_cache,
            self.is_neox_style, rotary_dim=self.rotary_dim, layer=self,
        )

    def forward_hip(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # vLLM selects HIP before OOT on ROCm platforms.
        if key is None:
            # The FL Q/K provider requires a key; retain native HIP/AITER here.
            return super().forward_hip(positions, query, key)
        return self.forward_oot(positions, query, key)


__all__ = ["RotaryEmbeddingFL"]
