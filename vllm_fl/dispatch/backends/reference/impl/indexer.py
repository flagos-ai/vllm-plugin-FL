# Copyright (c) 2026 BAAI. All rights reserved.

"""FP8 quantization, indexer cache and logits using PyTorch."""

import torch


def per_token_group_quant_fp8(x, group_size, eps=1e-10, scale_ue8m0=False):
    grouped = x.float().reshape(*x.shape[:-1], -1, group_size)
    maximum = torch.finfo(torch.float8_e4m3fn).max
    scales = grouped.abs().amax(-1).clamp_min(eps) / maximum
    if scale_ue8m0:
        # Round positive FP32 scales up to a power of two without scalar
        # fallback during graph capture in the installed PyTorch backend.
        bits = scales.abs().clamp_min(1e-10).view(torch.int32)
        scales = ((bits + 0x7FFFFF) & -0x800000).view(torch.float32)
    quantized = (grouped / scales.unsqueeze(-1)).clamp(-maximum, maximum)
    return quantized.reshape_as(x).to(torch.float8_e4m3fn), scales


def _indexer_cache_views(cache, head_dim):
    blocks, block_size = cache.shape[:2]
    flat = cache.view(blocks, -1)
    values = flat[:, : block_size * head_dim].view(torch.float8_e4m3fn)
    scales = flat[:, block_size * head_dim :].view(torch.float32)
    return values.view(blocks, block_size, head_dim), scales.view(
        blocks, block_size, -1
    )


def indexer_k_quant_and_cache(k, kv_cache, slot_mapping, quant_block_size, scale_fmt):
    quantized, scales = per_token_group_quant_fp8(
        k, quant_block_size, 1e-4, scale_fmt == "ue8m0"
    )
    values, cache_scales = _indexer_cache_views(kv_cache, k.shape[-1])
    block_size = kv_cache.shape[1]
    for row in range(slot_mapping.numel()):
        slot = slot_mapping[row : row + 1]
        block = (slot.clamp_min(0) // block_size).long()
        offset = (slot.clamp_min(0) % block_size).long()
        value = torch.where(
            (slot >= 0)[:, None],
            quantized[row : row + 1].float(),
            values[block, offset].float(),
        )
        scale = torch.where(
            (slot >= 0)[:, None], scales[row : row + 1], cache_scales[block, offset]
        )
        values.index_put_((block, offset), value.to(values.dtype))
        cache_scales.index_put_((block, offset), scale)


def cp_gather_indexer_k_quant_cache(cache, output, scales, block_table, cu_seq_lens):
    values, cache_scales = _indexer_cache_views(cache, output.shape[-1])
    positions = torch.arange(output.shape[0], device=cache.device)
    requests = torch.searchsorted(cu_seq_lens[1:], positions, right=True).long()
    local = positions - cu_seq_lens[requests]
    blocks = block_table[requests, (local // cache.shape[1]).long()].long()
    offsets = (local % cache.shape[1]).long()
    output.copy_(values[blocks, offsets])
    scales.view(torch.float32).reshape(output.shape[0], -1).copy_(
        cache_scales[blocks, offsets]
    )


def fp8_fp4_mqa_logits(q, kv, weights, starts, ends, clean_logits=True):
    query, query_scales = q
    key, key_scales = kv
    if query_scales is not None:
        raise NotImplementedError("PyTorch MQA provider currently supports FP8 Q")
    scores = torch.einsum("mhd,nd->mhn", query.float(), key.float()).relu()
    result = (scores * weights[:, :, None]).sum(1) * key_scales[None, :]
    if clean_logits:
        positions = torch.arange(key.shape[0], device=key.device)
        result = result.masked_fill(
            (positions[None, :] < starts[:, None])
            | (positions[None, :] >= ends[:, None]),
            float("-inf"),
        )
    return result


def fp8_fp4_paged_mqa_logits(
    q,
    cache,
    weights,
    context_lens,
    block_tables,
    schedule_metadata,
    max_model_len,
    clean_logits=False,
):
    query, query_scales = q
    if query_scales is not None:
        raise NotImplementedError("PyTorch paged MQA provider currently supports FP8 Q")
    if query.ndim == 3:
        query = query.unsqueeze(1)
    batch, next_n, heads, width = query.shape
    values, scales = _indexer_cache_views(cache, width)
    positions = torch.arange(max_model_len, device=query.device)
    if block_tables.ndim == 2:
        block_tables = block_tables[:, None, :].expand(-1, next_n, -1)
    columns = (positions // cache.shape[1]).clamp_max(block_tables.shape[-1] - 1).long()
    blocks = block_tables.reshape(batch * next_n, -1)[:, columns].long()
    offsets = (positions % cache.shape[1]).long()
    keys = values[blocks, offsets[None, :]].float()
    key_scales = scales[blocks, offsets[None, :], 0]
    scores = torch.einsum(
        "rhd,rnd->rhn", query.reshape(-1, heads, width).float(), keys
    ).relu()
    result = (scores * weights[:, :, None]).sum(1) * key_scales
    if context_lens.ndim == 1:
        lengths = (
            context_lens[:, None]
            - next_n
            + 1
            + torch.arange(next_n, device=query.device)
        )
    else:
        lengths = context_lens
    return result.masked_fill(
        positions[None, :] >= lengths.reshape(-1, 1), float("-inf")
    )
