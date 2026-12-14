# SPDX-License-Identifier: Apache-2.0
"""Page-local K8V4 storage using vLLM 0.32's opaque-state cache specification.

Each physical block holds K, packed V, and BF16x2 scales. Keeping them in one
block makes allocator page copies and prefix-cache reuse preserve all three.
The logical allocator view is [blocks, 1, 1, page_bytes]; kernels receive
strided [blocks, tokens, heads, channels] views of the same storage.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

import torch
from flag_gems.runtime.backend._iluvatar.deprecated.paged_gqa_attention import (
    compute_k8v4_page_bytes,
)

from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode

from vllm_fl.compilation.rope_kv_fusion_pass import (
    dispatch_layer_qk_norm_rope_and_kv_cache_update,
    dispatch_layer_rope_and_kv_cache_update,
    fake_layer_qk_norm_rope_and_kv_cache_update,
    fake_layer_rope_and_kv_cache_update,
)

logger = logging.getLogger(__name__)
SUPPORTED_K8V4_HEAD_DIMS = (64, 128, 256)

for name, op, fake in (
    (
        "fused_rope_and_cache_k8v4",
        dispatch_layer_rope_and_kv_cache_update,
        fake_layer_rope_and_kv_cache_update,
    ),
    (
        "fused_qk_norm_rope_and_cache_k8v4",
        dispatch_layer_qk_norm_rope_and_kv_cache_update,
        fake_layer_qk_norm_rope_and_kv_cache_update,
    ),
):
    if not hasattr(torch.ops.vllm, name):
        direct_register_custom_op(
            op_name=name, op_func=op, mutates_args=[], fake_impl=fake
        )


def enable_auto_iluvatar_kv_cache_config(vllm_config: Any) -> bool:
    """Upgrade `cache_config.cache_dtype='auto'` to `'int8_per_token_head'` (`DG-R2-K8V4`)."""
    if vllm_config is None:
        return False
    cache_config = getattr(vllm_config, "cache_config", None)
    if cache_config is None or getattr(cache_config, "cache_dtype", None) != "auto":
        return False
    if getattr(cache_config, "block_size", None) not in (None, 16):
        return False

    model_config = getattr(vllm_config, "model_config", None)
    if model_config is not None:
        if any(
            bool(getattr(model_config, k, False))
            for k in ("is_attention_free", "use_mla", "is_hybrid", "is_encoder_decoder")
        ):
            return False
        mm_attr = getattr(model_config, "is_multimodal_model", False)
        if mm_attr() if callable(mm_attr) else bool(mm_attr):
            return False
        dtype = getattr(model_config, "dtype", None)
        if dtype is not None and dtype != torch.bfloat16:
            return False
        if getattr(cache_config, "sliding_window", None) not in (None, 0, -1, (-1, -1)):
            return False
        hf_cfg = getattr(model_config, "hf_text_config", None) or getattr(
            model_config, "hf_config", None
        )
        if hf_cfg is not None:
            if bool(getattr(hf_cfg, "attn_logit_softcapping", None)):
                return False
            if (
                not getattr(model_config, "disable_sliding_window", False)
                and getattr(hf_cfg, "use_sliding_window", True) is not False
            ):
                sw_mc = (
                    model_config.get_sliding_window()
                    if hasattr(model_config, "get_sliding_window")
                    else getattr(hf_cfg, "sliding_window", None)
                )
                if sw_mc not in (None, 0, -1, (-1, -1)):
                    return False
            layer_types = getattr(hf_cfg, "layer_types", None)
            if isinstance(layer_types, (list, tuple)) and any(
                lt != "full_attention" for lt in layer_types
            ):
                return False
        try:
            if model_config.get_head_size() not in SUPPORTED_K8V4_HEAD_DIMS:
                return False
        except Exception:
            return False
        parallel_config = getattr(vllm_config, "parallel_config", None)
        nh = nkv = None
        if (
            parallel_config is not None
            and hasattr(model_config, "get_num_attention_heads")
            and hasattr(model_config, "get_num_kv_heads")
        ):
            try:
                nh = int(model_config.get_num_attention_heads(parallel_config))
                nkv = int(model_config.get_num_kv_heads(parallel_config))
            except Exception:
                nh = nkv = None
        if (nh is None or nkv is None) and hf_cfg is not None:
            tp_size = max(
                1, int(getattr(parallel_config, "tensor_parallel_size", 1) or 1)
            )
            raw_nh = getattr(hf_cfg, "num_attention_heads", None)
            raw_nkv = getattr(hf_cfg, "num_key_value_heads", raw_nh)
            if isinstance(raw_nh, int) and isinstance(raw_nkv, int):
                nh, nkv = raw_nh // tp_size, max(1, raw_nkv // tp_size)
        if (nh is not None and nkv is not None) and (
            nh <= 0 or nkv <= 0 or nh % nkv != 0 or (not 1 <= nh // nkv <= 32)
        ):
            return False

    cache_config.cache_dtype = "int8_per_token_head"
    logger.info(
        "[FL-Iluvatar] Auto-upgraded KV cache dtype from 'auto' to "
        "'int8_per_token_head' (DG-R2-K8V4 6272 B/page + BF16x2 Page-Tail)."
    )
    return True


def customize_k8v4_spec(spec: AttentionSpec) -> AttentionSpec:
    """Describe one opaque K8V4 page without changing global AttentionSpec."""
    if (
        spec.kv_quant_mode != KVQuantMode.INT8_PER_TOKEN_HEAD
        or spec.dtype != torch.int8
        or spec.block_size != 16
        or spec.head_size not in SUPPORTED_K8V4_HEAD_DIMS
        or spec.head_size_v != spec.head_size
    ):
        raise ValueError(
            "Iluvatar K8V4 requires int8_per_token_head, block size 16 and equal K/V dimensions 64/128/256"
        )
    return replace(
        spec,
        num_head_slots=1,
        tokens_per_state=spec.block_size,
        state_content_bytes=compute_k8v4_page_bytes(
            spec.block_size, spec.num_kv_heads, spec.head_size
        ),
    )


def is_k8v4_cache_tensor(
    kv_cache: torch.Tensor, num_kv_heads: int, head_size: int
) -> bool:
    return (
        kv_cache.dtype == torch.int8
        and kv_cache.ndim == 4
        and kv_cache.shape[1:3] == (1, 1)
        and kv_cache.shape[3] == compute_k8v4_page_bytes(16, num_kv_heads, head_size)
    )


def supports_cache(impl: Any, kv_cache: torch.Tensor) -> bool:
    if impl.kv_cache_dtype == "int8_per_token_head":
        return is_k8v4_cache_tensor(kv_cache, impl.num_kv_heads, impl.head_size)
    return (
        kv_cache.dtype == torch.bfloat16
        and kv_cache.ndim == 4
        and kv_cache.shape[1:] == (impl.num_kv_heads, 16, 2 * impl.head_size)
    )


def carve_page_local_k8v4_views(
    kv_cache: torch.Tensor, num_kv_heads: int, head_size: int
):
    """Create zero-copy payload/scale views, respecting layer offsets and strides.

    Binding never initializes scales: a rebind must preserve prefix-cached data.
    New slots are written (including scales) before attention can read them.
    """
    if not is_k8v4_cache_tensor(kv_cache, num_kv_heads, head_size):
        raise ValueError("Unexpected Iluvatar K8V4 cache format")
    blocks, block_size = kv_cache.shape[0], 16
    offset, page_stride = kv_cache.storage_offset(), kv_cache.stride(0)
    k_bytes = block_size * num_kv_heads * head_size
    v_bytes = k_bytes // 2
    scale_offset = offset + k_bytes + v_bytes
    if scale_offset % 4 or page_stride % 4 or kv_cache.stride(-1) != 1:
        raise ValueError(
            "K8V4 pages require contiguous content and 4-byte aligned scales"
        )
    storage = kv_cache.untyped_storage()
    base_i8 = torch.empty(0, dtype=torch.int8, device=kv_cache.device).set_(storage)
    base_bf16 = torch.empty(0, dtype=torch.bfloat16, device=kv_cache.device).set_(
        storage
    )
    base_i32 = torch.empty(0, dtype=torch.int32, device=kv_cache.device).set_(storage)
    key = torch.as_strided(
        base_i8,
        (blocks, block_size, num_kv_heads, head_size),
        (page_stride, num_kv_heads * head_size, head_size, 1),
        offset,
    )
    value = torch.as_strided(
        base_i8,
        (blocks, block_size, num_kv_heads, head_size // 2),
        (page_stride, 1, block_size * head_size // 2, block_size),
        offset + k_bytes,
    )
    shape = (blocks, block_size, num_kv_heads)
    scales = torch.as_strided(
        base_i32, shape, (page_stride // 4, num_kv_heads, 1), scale_offset // 4
    )
    k_scale = torch.as_strided(
        base_bf16, shape, (page_stride // 2, num_kv_heads * 2, 2), scale_offset // 2
    )
    v_scale = torch.as_strided(
        base_bf16, shape, (page_stride // 2, num_kv_heads * 2, 2), scale_offset // 2 + 1
    )
    return key, value, k_scale, v_scale, scales


def bind_kv_cache_bundle(impl: Any, kv_cache: torch.Tensor) -> tuple[Any, ...]:
    """Bind strided FlagGems views over the allocator-owned cache pages."""
    int8_kv = impl.kv_cache_dtype == "int8_per_token_head"
    if int8_kv:
        kc, vc, ks, vs, ps = carve_page_local_k8v4_views(
            kv_cache, impl.num_kv_heads, impl.head_size
        )
        impl._k_scale_cache, impl._v_scale_cache = ks, vs
        attn_ks = attn_vs = ps
        attn_ks_s, attn_vs_s = ps.stride(), (0, 0, 0)
    else:
        kc, vc = kv_cache.transpose(1, 2).split(impl.head_size, dim=-1)
        ks = vs = kc
        ps = None
        attn_ks = attn_vs = None
        attn_ks_s = attn_vs_s = (0, 0, 0)
    impl._fl_packed_scale_cache = ps
    kc_s, vc_s = kc.stride(), vc.stride()
    wide_kv = any(
        sum((sz - 1) * st for sz, st in zip(t.shape, t.stride())) > 2**31 - 1
        for t in (kc, vc)
    )
    bundle = (
        kc,
        vc,
        ks,
        vs,
        ps,
        attn_ks,
        attn_vs,
        kc_s,
        vc_s,
        ks.stride() if int8_kv else (0, 0, 0),
        vs.stride() if int8_kv else (0, 0, 0),
        ps.stride() if ps is not None else (0, 0, 0),
        attn_ks_s,
        attn_vs_s,
        wide_kv,
        int8_kv,
        int8_kv,
        int8_kv,
    )
    impl._fl_kv_ptr, impl._fl_key_cache, impl._fl_value_cache = (
        kv_cache.data_ptr(),
        kc,
        vc,
    )
    impl._fl_bound_kv_sig = (
        kv_cache.data_ptr(),
        kv_cache.shape,
        kv_cache.dtype,
        kv_cache.stride(),
    )
    impl._fl_bound_kv_bundle = bundle
    return bundle
