# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

"""Ascend BF16 adapter for vLLM's MiniMax M3 Q/K preprocessing."""

import torch


def _normalize_and_rotate(x, weight, cos, sin, eps):
    import torch_npu

    normalized, _ = torch_npu.npu_rms_norm(
        x.float(), weight.float().add(1), epsilon=eps
    )
    rotary_dim = cos.shape[-1]
    leading = normalized[..., :rotary_dim].contiguous().unsqueeze(2)
    rotated = torch_npu.npu_rotary_mul(leading, cos, sin).squeeze(2)
    return torch.cat((rotated, normalized[..., rotary_dim:]), dim=-1).to(x.dtype)


def _cache_write(cache, values, slots, block_size):
    """Prepare a scatter on pitch-aware token rows owned by this cache."""
    if slots is None or slots.shape != (values.shape[0],) or slots.dtype != torch.long:
        raise ValueError("MiniMax M3 cache write requires one int64 slot per token")
    if (
        cache.ndim != 3
        or cache.dtype != values.dtype
        or cache.shape[1:] != (block_size, values.shape[1])
        or cache.stride(2) != 1
        or cache.stride(1) != values.shape[1]
        or cache.stride(0) % cache.stride(1)
    ):
        raise ValueError("MiniMax M3 cache requires contiguous rows in strided pages")
    page_rows = cache.stride(0) // cache.stride(1)
    if page_rows < block_size or not cache.shape[0]:
        raise ValueError("MiniMax M3 cache page stride cannot fit a block")
    flat_cache = cache.as_strided(
        ((cache.shape[0] - 1) * page_rows + block_size, cache.shape[2]),
        (cache.stride(1), 1),
    )
    valid = slots >= 0
    logical_slots = slots[valid]
    physical_slots = logical_slots.div(
        block_size, rounding_mode="floor"
    ) * page_rows + logical_slots.remainder(block_size)
    return flat_cache, physical_slots.to(torch.int32).unsqueeze(1), values[valid]


def fused_minimax_m3_qknorm_rope_kv_insert(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    rotary_dim: int,
    eps: float,
    index_q_norm_weight: torch.Tensor | None = None,
    index_k_norm_weight: torch.Tensor | None = None,
    num_index_heads: int = 0,
    slot_mapping: torch.Tensor | None = None,
    index_slot_mapping: torch.Tensor | None = None,
    kv_cache: torch.Tensor | None = None,
    index_cache: torch.Tensor | None = None,
    block_size: int = 0,
    q_out: torch.Tensor | None = None,
    index_q_out: torch.Tensor | None = None,
    kv_cache_dtype: str = "auto",
    skip_index_branch: bool = False,
    q_fp8_out: torch.Tensor | None = None,
    q_fp8_scale: float = 1.0,
    kv_k_scale: torch.Tensor | None = None,
    kv_v_scale: torch.Tensor | None = None,
) -> None:
    """Apply Gemma RMSNorm and partial NeoX RoPE, then update the supplied views."""
    import torch_npu

    if (
        qkv.dtype != torch.bfloat16
        or kv_cache_dtype not in ("auto", "bfloat16")
        or q_fp8_out is not None
        or q_fp8_scale != 1.0
        or kv_k_scale is not None
        or kv_v_scale is not None
    ):
        raise NotImplementedError("Ascend MiniMax M3 preprocessing supports BF16 only")
    if qkv.ndim != 2 or num_heads <= 0 or num_kv_heads <= 0 or num_index_heads < 0:
        raise ValueError("Invalid MiniMax M3 projection shape or head count")
    if (
        not 0 < rotary_dim <= 128
        or rotary_dim % 8
        or cos_sin_cache.ndim != 2
        or cos_sin_cache.shape[1] != rotary_dim
        or positions.shape != (qkv.shape[0],)
        or positions.dtype != torch.long
    ):
        raise ValueError("Invalid MiniMax M3 partial NeoX RoPE inputs")

    has_index = num_index_heads > 0
    process_index = has_index and not skip_index_branch
    widths = [num_heads * 128, num_kv_heads * 128, num_kv_heads * 128]
    if has_index:
        widths.extend((num_index_heads * 128, 128))
    q, k, v, *index = qkv.split(widths, dim=-1)
    sources = [(q, q_norm_weight, q_out), (k, k_norm_weight, None)]
    if process_index:
        sources.extend(
            (
                (index[0], index_q_norm_weight, index_q_out),
                (index[1], index_k_norm_weight, None),
            )
        )
    elif index_q_out is not None:
        raise ValueError("MiniMax M3 index output requires index preprocessing")
    for src, weight, out in sources:
        if weight is None or weight.shape != (128,) or weight.dtype != qkv.dtype:
            raise ValueError(
                "MiniMax M3 requires one BF16 RMSNorm weight per head channel"
            )
        if out is not None and (
            out.shape != src.shape or out.dtype != qkv.dtype or not out.is_contiguous()
        ):
            raise ValueError("Invalid MiniMax M3 normalized query output")

    if not qkv.shape[0]:
        return
    cos, sin = cos_sin_cache.index_select(0, positions).float().chunk(2, dim=-1)
    cos = cos.repeat(1, 2)[:, None, None, :].contiguous()
    sin = sin.repeat(1, 2)[:, None, None, :].contiguous()
    transformed = [
        _normalize_and_rotate(
            src.unflatten(-1, (-1, 128)), weight, cos, sin, eps
        ).flatten(1)
        for src, weight, _ in sources
    ]

    writes = []
    if kv_cache is not None:
        if (
            block_size != 128
            or kv_cache.ndim != 4
            or kv_cache.shape[1:] != (num_kv_heads, block_size, 256)
        ):
            raise ValueError("MiniMax M3 main cache requires packed 128-token pages")
        main = kv_cache.transpose(1, 2).view(kv_cache.shape[0], block_size, -1)
        key_value = torch.cat(
            (transformed[1].unflatten(-1, (-1, 128)), v.unflatten(-1, (-1, 128))),
            dim=-1,
        ).flatten(1)
        writes.append(_cache_write(main, key_value, slot_mapping, block_size))
        if process_index:
            if index_cache is None:
                raise ValueError(
                    "MiniMax M3 sparse cache write requires an index cache"
                )
            index_slots = (
                slot_mapping if index_slot_mapping is None else index_slot_mapping
            )
            writes.append(
                _cache_write(index_cache, transformed[3], index_slots, block_size)
            )
    elif (
        slot_mapping is not None
        or index_cache is not None
        or index_slot_mapping is not None
    ):
        raise ValueError("MiniMax M3 cache metadata requires a main cache")

    for (src, _, out), value in zip(sources, transformed, strict=True):
        (src if out is None else out).copy_(value)
    for target, indices, updates in writes:
        if indices.numel():
            torch_npu.npu_scatter_nd_update_(target, indices, updates)
