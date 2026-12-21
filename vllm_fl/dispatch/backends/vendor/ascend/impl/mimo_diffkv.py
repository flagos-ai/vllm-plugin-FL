# Copyright (c) 2026 BAAI. All rights reserved.
"""MiMo BF16 DiffKV adapter for the Ascend eager runner."""

from dataclasses import replace
from threading import Lock

import torch
import torch_npu
from torch.nn.functional import pad
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from vllm_fl.dispatch import BackendImplKind, get_default_manager

from .attention import AscendAttentionBackend, AscendAttentionBackendImpl

_NAME = "ASCEND_MIMO_DIFFKV"
_LOCK = Lock()
_QK_DIM = 192
_V_DIM = 128


def select_backend(config):
    text = config.model_config.hf_text_config
    if (
        config.model_config.dtype != torch.bfloat16
        or config.quant_config is not None
        or config.cache_config.cache_dtype not in ("auto", "bfloat16")
        or config.speculative_config is not None
        or not config.model_config.enforce_eager
    ):
        raise ValueError(
            "MiMo DiffKV requires eager BF16 weights and cache without speculation"
        )
    if config.parallel_config.tensor_parallel_size not in (8, 16):
        raise ValueError("MiMo DiffKV requires TP8 or TP16 for uniform KV pages")
    if (
        text.swa_head_dim,
        text.swa_v_head_dim,
        text.num_key_value_heads,
        text.swa_num_key_value_heads,
        text.sliding_window_size,
    ) != (192, 128, 4, 8, 128):
        raise ValueError("Unsupported MiMo sliding window or head dimensions")
    # ATB can reuse the first rotation table across global and SWA layers,
    # even when the two tables have distinct addresses and frequencies.
    rotary = get_default_manager().resolve_candidates("rotary_embedding")[0]
    if rotary.kind != BackendImplKind.REFERENCE:
        raise ValueError(
            "MiMo requires VLLM_FL_PER_OP='rotary_embedding=reference' "
            "to preserve distinct global and sliding-window RoPE frequencies"
        )
    requested = config.attention_config.backend
    if requested is not None and requested.name != _NAME:
        raise ValueError(f"MiMo DiffKV cannot use {requested.name}")
    if not callable(getattr(torch_npu, "npu_fused_infer_attention_score_v2", None)):
        raise RuntimeError("MiMo requires Ascend fused infer attention v2")
    schema = torch.ops.npu.npu_fused_infer_attention_score_v2.default._schema
    if "learnable_sink" not in {arg.name for arg in schema.arguments}:
        raise RuntimeError("MiMo requires learnable_sink support")
    path = f"{__name__}.MiMoDiffKVBackend"
    with _LOCK:
        backend = getattr(AttentionBackendEnum, _NAME, None)
        if backend is None:
            return AttentionBackendEnum.register(_NAME, path)
        if backend.get_path() != path:
            raise RuntimeError(f"Conflicting attention backend {_NAME}")
        return backend


class MiMoDiffKVBackend(AscendAttentionBackend):
    @staticmethod
    def get_name():
        return _NAME

    @staticmethod
    def set_head_size_v(head_size_v):
        if head_size_v != _V_DIM:
            raise ValueError("MiMo requires 128-dimensional values")

    @classmethod
    def customize_spec(cls, spec):
        # V2 binds planar cache views using the physical value width. The
        # attention layer retains its logical 128-wide output projection.
        if spec.head_size != _QK_DIM or spec.head_size_v not in (_V_DIM, _QK_DIM):
            raise ValueError("Unsupported MiMo KV cache head dimensions")
        return super().customize_spec(replace(spec, head_size_v=_QK_DIM))

    @staticmethod
    def get_impl_cls():
        return MiMoDiffKVImpl


class MiMoDiffKVImpl(AscendAttentionBackendImpl):
    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output=None,
        output_scale=None,
        output_block_scale=None,
    ):
        if output is None or output_scale is not None or output_block_scale is not None:
            raise ValueError("MiMo requires a BF16 output buffer without quantization")
        if attn_metadata is None:
            return output.zero_()
        if (
            not attn_metadata.causal
            or self.head_size != _QK_DIM
            or value.shape[-1] != _V_DIM
        ):
            raise ValueError(
                "MiMo requires causal DiffKV attention with QK=192 and V=128"
            )

        # V2 binds the planar kernel view directly. V1 exposes the
        # block-first LHBNC manager view of the same storage.
        cache = kv_cache
        if cache.ndim == 4 and cache.shape[-1] == self.num_kv_heads * _QK_DIM:
            cache = cache.transpose(0, 1).unflatten(-1, (self.num_kv_heads, _QK_DIM))
        if (
            cache.ndim != 5
            or cache.shape[0] != 2
            or cache.shape[2:] != (128, self.num_kv_heads, _QK_DIM)
            or not cache.is_contiguous()
        ):
            raise ValueError(
                "MiMo requires planar Ascend KV storage with block size 128"
            )
        n = attn_metadata.num_actual_tokens
        window = self.sliding_window
        self.reshape_and_cache(
            key.contiguous(), pad(value, (0, _QK_DIM - _V_DIM)), cache, attn_metadata
        )
        k, v = cache.unbind()
        result, _ = torch_npu.npu_fused_infer_attention_score_v2(
            query[:n].contiguous(),
            k.flatten(2),
            v.flatten(2),
            input_layout="TND",
            actual_seq_qlen=attn_metadata.actual_seq_lengths_q,
            actual_seq_kvlen=attn_metadata.seq_lens_list,
            num_query_heads=self.num_heads,
            num_key_value_heads=self.num_kv_heads,
            softmax_scale=self.scale,
            block_table=attn_metadata.block_tables,
            block_size=k.shape[1],
            atten_mask=attn_metadata.attn_mask,
            learnable_sink=self.sinks,
            sparse_mode=4 if window else 3,
            pre_tokens=window - 1 if window else 2**31 - 1,
            next_tokens=0,
        )
        output[:n].copy_(result[..., :_V_DIM])
        return output
