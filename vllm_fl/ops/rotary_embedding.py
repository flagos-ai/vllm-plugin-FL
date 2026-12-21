# Copyright (c) 2025 BAAI. All rights reserved.


from collections.abc import Callable

import torch

from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.platforms import current_platform

from vllm_fl.dispatch import CachedOp

_rotary_embedding = CachedOp("rotary_embedding")


def compute_rope_cache_on_host(compute: Callable[[], torch.Tensor]) -> torch.Tensor:
    """Build a RoPE cache on CPU for MUSA and move it back to its device.

    Computing the cache on the accelerator can route through MUSA's
    PrivateUse1 host-scalar copy path.  Building it on CPU matches the
    HuggingFace reference and keeps cache construction off that path.  Other
    devices, including meta and CPU construction, keep the upstream behavior.
    """
    if current_platform.device_type != "musa":
        return compute()
    with torch.device("cpu"):
        cache = compute()
    return cache.to(torch.device(current_platform.device_type))


class RotaryEmbeddingFL(RotaryEmbedding):
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        is_neox_style: bool,
        dtype: torch.dtype,
        init_cache: bool = True,
    ) -> None:
        super().__init__(
            head_size,
            rotary_dim,
            max_position_embeddings,
            base,
            is_neox_style,
            dtype,
            init_cache,
        )
        if current_platform.device_type == "npu":
            from vllm_fl.dispatch.backends.vendor.ascend.impl.rotary import (
                initialize_rotary_embedding_ascend,
            )

            initialize_rotary_embedding_ascend()

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        """Compute the RoPE cache on CPU on MUSA, then return it to its device."""
        return compute_rope_cache_on_host(super()._compute_cos_sin_cache)

    def forward_oot(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # The FL rotary backends require both query and key.  vLLM 0.28 also
        # calls RotaryEmbedding with key=None for cross-layer KV sharing, so
        # preserve the upstream native path for that supported input.
        if key is None:
            return self.forward_native(positions, query, key)

        cos_sin_cache = self._match_cos_sin_cache_dtype(query)
        positions = positions.flatten()
        num_tokens = positions.shape[0]

        query_shape = query.shape
        key_shape = key.shape
        query = query.view(num_tokens, -1, self.head_size)
        key = key.view(num_tokens, -1, self.head_size)

        query_rot = query[..., : self.rotary_dim]
        key_rot = key[..., : self.rotary_dim]
        if self.rotary_dim < self.head_size:
            query_pass = query[..., self.rotary_dim :]
            key_pass = key[..., self.rotary_dim :]

        cos, sin = cos_sin_cache.chunk(2, dim=-1)

        q_embed, k_embed = _rotary_embedding(
            self,
            query_rot,
            key_rot,
            cos,
            sin,
            positions,
            not self.is_neox_style,  # rotary_interleaved
            True,  # inplace
        )

        if self.rotary_dim < self.head_size:
            query = torch.cat((q_embed, query_pass), dim=-1).reshape(query_shape)
            key = torch.cat((k_embed, key_pass), dim=-1).reshape(key_shape)
        else:
            query = q_embed.reshape(query_shape)
            key = k_embed.reshape(key_shape)

        return query, key

    def forward_cuda(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self.forward_oot(positions, query, key)


__all__ = ["RotaryEmbeddingFL"]
