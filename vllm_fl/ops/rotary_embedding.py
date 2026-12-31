# Copyright (c) 2025 BAAI. All rights reserved.

import logging

import torch

from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.platforms import current_platform

from vllm_fl.dispatch import CachedOp

logger = logging.getLogger(__name__)

_rotary_embedding = CachedOp("rotary_embedding")
_apply_rotary_emb = CachedOp("apply_rotary_emb")


def apply_rotary_emb_dispatch(
    self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Route vLLM's single-tensor RoPE through the FL backend policy."""
    return _apply_rotary_emb(self, x, cos, sin)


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


def patch_oot_rotary_embedding_subclasses() -> None:
    """Route standard RotaryEmbedding subclasses through FL OOT dispatch.

    CustomOp's OOT registry matches exact class names, so subclasses created by
    get_rope() for scaled RoPE variants (for example Llama3RotaryEmbedding for
    rope_scaling=llama3) are not replaced by RotaryEmbeddingFL. They fall back
    to CustomOp.forward_oot -> forward_native(), whose
    ``cos_sin_cache.index_select(0, positions)`` can be very slow under
    FlagGems for large position caches.

    Patch only subclasses that inherit the upstream forward_native and
    forward_cuda implementations unchanged; variants with custom forward math
    (such as FourierRotaryEmbedding) keep their own path.
    """
    patched: list[str] = []

    def _iter_subclasses(cls: type) -> list[type]:
        result: list[type] = []
        for sub in cls.__subclasses__():
            result.append(sub)
            result.extend(_iter_subclasses(sub))
        return result

    upstream_forward_native = getattr(RotaryEmbedding, "forward_native", None)
    upstream_forward_cuda = getattr(RotaryEmbedding, "forward_cuda", None)
    for cls in _iter_subclasses(RotaryEmbedding):
        if cls is RotaryEmbeddingFL:
            continue
        if "forward_oot" in cls.__dict__:
            continue
        if getattr(cls, "forward_native", None) is not upstream_forward_native:
            continue
        if getattr(cls, "forward_cuda", None) is not upstream_forward_cuda:
            continue
        cls.forward_oot = RotaryEmbeddingFL.forward_oot
        patched.append(cls.__name__)

    if not patched:
        return
    if current_platform.device_type == "npu":
        from vllm_fl.dispatch.backends.vendor.ascend.impl.rotary import (
            initialize_rotary_embedding_ascend,
        )

        initialize_rotary_embedding_ascend()
    logger.info(
        "Routing RotaryEmbedding subclasses through FL OOT dispatch: %s",
        ", ".join(patched),
    )


__all__ = ["RotaryEmbeddingFL", "patch_oot_rotary_embedding_subclasses"]
