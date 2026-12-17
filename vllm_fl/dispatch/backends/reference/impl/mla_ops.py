# Copyright (c) 2026 BAAI. All rights reserved.
"""Sparse MLA and indexer reference operators implemented in PyTorch."""

import torch


def _topk(logits, starts, ends, indices, top_k):
    positions = torch.arange(logits.shape[-1], device=logits.device)
    valid = (positions[None, :] >= starts.reshape(-1, 1)) & (
        positions[None, :] < ends.reshape(-1, 1)
    )
    width = min(top_k, logits.shape[-1])
    selected = logits.masked_fill(~valid, float("-inf")).topk(width, dim=-1).indices
    in_range = (selected >= starts.reshape(-1, 1)) & (selected < ends.reshape(-1, 1))
    selected = torch.where(in_range, selected, -1)
    indices.fill_(-1)
    indices[:, :width].copy_(selected)


def top_k_per_row_prefill(
    logits, starts, ends, indices, num_rows, stride0, stride1, top_k
):
    _topk(
        logits[:num_rows], starts[:num_rows], ends[:num_rows], indices[:num_rows], top_k
    )

    selected = indices[:num_rows]
    selected.copy_(torch.where(selected >= 0, selected - starts[:num_rows, None], -1))


def top_k_per_row_decode(
    logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k
):
    if seq_lens.ndim == 2:
        lengths = seq_lens.reshape(-1)
    elif next_n > 1:
        lengths = (
            seq_lens[:, None] - next_n + 1 + torch.arange(next_n, device=logits.device)
        ).reshape(-1)
    else:
        lengths = seq_lens
    _topk(
        logits[:num_rows],
        torch.zeros_like(lengths[:num_rows]),
        lengths[:num_rows],
        indices[:num_rows],
        top_k,
    )


def concat_mla_q(nope, rope, output):
    output.copy_(
        torch.cat((nope, rope.expand(*nope.shape[:-1], rope.shape[-1])), dim=-1)
    )


def concat_and_cache_mla(kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale):
    if kv_cache_dtype not in ("auto", "bfloat16"):
        raise NotImplementedError("PyTorch MLA cache provider currently supports BF16")
    combined = torch.cat((kv_c, k_pe), dim=-1)
    for row in range(slot_mapping.numel()):
        slot = slot_mapping[row : row + 1]
        block = (slot.clamp_min(0) // kv_cache.shape[1]).long()
        offset = (slot.clamp_min(0) % kv_cache.shape[1]).long()
        value = torch.where(
            (slot >= 0)[:, None], combined[row : row + 1], kv_cache[block, offset]
        )
        kv_cache.index_put_((block, offset), value)


def flash_mla_sparse_fwd(
    q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None
):
    ids = indices[:, 0].long()
    valid = (ids >= 0) & (ids < kv.shape[0])
    if topk_length is not None:
        valid &= (
            torch.arange(ids.shape[-1], device=q.device)[None, :] < topk_length[:, None]
        )
    gathered = kv[:, 0][ids.clamp(0, kv.shape[0] - 1)]
    gathered = torch.where(valid[:, :, None], gathered, 0)
    scores = torch.bmm(q.float(), gathered.float().transpose(1, 2)) * sm_scale
    scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
    maximum = scores.amax(-1)
    lse = torch.logsumexp(scores, dim=-1)
    probabilities = torch.softmax(scores, dim=-1)
    probabilities = torch.where(valid.any(-1)[:, None, None], probabilities, 0)
    output = torch.bmm(probabilities, gathered[..., :d_v].float())
    if attn_sink is not None:
        output *= torch.sigmoid(lse - attn_sink)[:, :, None]
    lse = torch.where(valid.any(-1)[:, None], lse, float("inf"))
    return output.to(q.dtype), maximum, lse


def compute_global_topk_indices_and_lens(
    topk_indices, token_to_req_indices, block_table, block_size
):
    blocks = topk_indices // block_size
    valid = (topk_indices >= 0) & (blocks < block_table.shape[1])
    pages = block_table[
        token_to_req_indices.long()[:, None],
        blocks.clamp(0, block_table.shape[1] - 1).long(),
    ]
    indices = torch.where(valid, pages * block_size + topk_indices % block_size, -1)
    return indices, valid.sum(dim=1, dtype=torch.int32)
