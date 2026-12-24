# Copyright (c) 2026 BAAI. All rights reserved.

"""Vision encoder attention using the installed Hygon FlashAttention library."""

import torch

from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention
from vllm.v1.attention.backends.registry import AttentionBackendEnum


@torch.library.custom_op("vllm_fl::hygon_vit_flash_attention", mutates_args=())
def _vit_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    starts: torch.Tensor,
    max_seqlen: torch.Tensor | None,
    max_length: int,
    scale: float,
) -> torch.Tensor:
    from flash_attn import flash_attn_varlen_func

    # vLLM keeps max_seqlen on the host. A device scalar would synchronize
    # during graph capture, so use the static upper bound in that case.
    if max_seqlen is not None and max_seqlen.device.type == "cpu":
        max_length = int(max_seqlen.item())
    return flash_attn_varlen_func(
        query,
        key,
        value,
        starts,
        starts,
        max_length,
        max_length,
        dropout_p=0.0,
        softmax_scale=scale,
        causal=False,
    ).contiguous()


@_vit_flash_attention.register_fake
def _vit_flash_attention_fake(query, key, value, starts, max_seqlen, max_length, scale):
    return query.new_empty(query.shape)


class HygonMMEncoderAttention(MMEncoderAttention):
    def forward_native(
        self, query, key, value, cu_seqlens=None, max_seqlen=None, sequence_lengths=None
    ):
        if self.attn_backend != AttentionBackendEnum.FLASH_ATTN:
            return super().forward_native(
                query, key, value, cu_seqlens, max_seqlen, sequence_lengths
            )

        if (cu_seqlens is None) != (max_seqlen is None):
            raise ValueError("cu_seqlens and max_seqlen must be supplied together")
        batch, length = query.shape[:2]
        if key.shape[:2] != (batch, length) or value.shape[:2] != (batch, length):
            raise ValueError(
                "Vision self-attention requires matching Q/K/V batch and sequence lengths"
            )
        if not query.numel():
            return torch.empty_like(query)
        q = query.reshape(-1, self.num_heads, self.head_size)
        k = key.reshape(-1, self.num_kv_heads, self.head_size)
        v = value.reshape_as(k)
        if cu_seqlens is None:
            cu_seqlens = torch.arange(
                0, (batch + 1) * length, length, dtype=torch.int32, device=q.device
            )
            max_length = length
        else:
            max_length = q.shape[0]
        output = _vit_flash_attention(
            q, k, v, cu_seqlens.contiguous(), max_seqlen, max_length, self.scale
        )
        return output.reshape_as(query)


def register_mm_encoder_attention() -> None:
    """Register the Hygon implementation before vision layers are instantiated."""
    if op_registry_oot.get("MMEncoderAttention") is not HygonMMEncoderAttention:
        MMEncoderAttention.register_oot(HygonMMEncoderAttention)
