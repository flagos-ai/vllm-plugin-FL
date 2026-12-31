# Copyright (c) 2026 BAAI. All rights reserved.
"""Hygon AITER attention with LightOp paged KV cache updates."""

from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
    RocmAiterUnifiedAttentionBackend,
    RocmAiterUnifiedAttentionImpl,
)


class HygonAttentionBackend(RocmAiterUnifiedAttentionBackend):
    supported_kv_cache_dtypes = ["auto", "float16", "bfloat16"]

    @staticmethod
    def get_impl_cls():
        return HygonAttentionImpl


class HygonAttentionImpl(RocmAiterUnifiedAttentionImpl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.kv_cache_dtype not in HygonAttentionBackend.supported_kv_cache_dtypes:
            raise NotImplementedError(
                f"Hygon AITER attention does not support {self.kv_cache_dtype} KV cache"
            )

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if (
            self.attn_type in (AttentionType.ENCODER, AttentionType.ENCODER_ONLY)
            or not slot_mapping.numel()
        ):
            return
        from lightop import reshape_and_cache_cuda

        key_cache, value_cache = self._split_kv_cache(kv_cache)
        blocks, page_size, heads, dim = key_cache.shape
        row = heads * dim
        if key_cache.stride(0) % row or key_cache.stride()[1:] != (row, dim, 1):
            raise ValueError("LightOp requires token-aligned NHD cache pages")
        page_stride = key_cache.stride(0) // row
        # LightOp stores K as HND and V as HDN. With one token per block both
        # views address the same NHD token rows expected by AITER.
        span = (blocks - 1) * page_stride + page_size
        k = key_cache.as_strided((span, heads, 1, dim), (row, dim, dim, 1))
        v = value_cache.as_strided((span, heads, dim, 1), (row, dim, 1, 1))
        slots = slot_mapping
        if page_stride != page_size:
            slots = slots + (slots // page_size) * (page_stride - page_size)
        tokens = slots.numel()
        reshape_and_cache_cuda(
            key[:tokens].to(k.dtype),
            value[:tokens].to(v.dtype),
            k,
            v,
            slots,
            "auto",
            layer._k_scale,
            layer._v_scale,
        )

    def _forward_encoder_attention(
        self, query, key, value, output, attn_metadata, layer
    ):
        from flash_attn import flash_attn_varlen_func

        starts = attn_metadata.query_start_loc
        length = attn_metadata.max_query_len
        result = flash_attn_varlen_func(
            query,
            key,
            value,
            starts,
            starts,
            length,
            length,
            softmax_scale=self.scale,
            causal=False,
            window_size=self.sliding_window,
            alibi_slopes=self.alibi_slopes,
            softcap=self.logits_soft_cap,
        )
        output.copy_(result)
        return output
