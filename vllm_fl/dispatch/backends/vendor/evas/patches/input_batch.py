# Copyright (c) 2026 BAAI. All rights reserved.
"""PyTorch replacements for the V2 model runner's batch metadata kernels.

``vllm/v1/worker/gpu/input_batch.py`` builds and advances the per-step input
batch with Triton kernels that the LPU compiler rejects.  Everything they touch
is request-scale metadata, so the index math runs on the host and only the
slices that actually change are moved.

Restore condition: reinstall the upstream input-batch kernels once the EVAS
Triton backend compiles them, and re-run the contract probe.
"""

from __future__ import annotations

import torch

from ._torch_shim import install_shim

_PATCHED = False


def _host(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.cpu().long()


def _ragged(base: torch.Tensor, cu: torch.Tensor) -> torch.Tensor:
    """``base[req] + offset`` for every token, concatenated over requests."""
    lengths = cu[1:] - cu[:-1]
    total = int(lengths.sum())
    offsets = torch.arange(total) - torch.repeat_interleave(cu[:-1], lengths)
    return torch.repeat_interleave(base, lengths) + offsets


def prepare_prefill_inputs(
    input_ids: torch.Tensor,
    next_prefill_tokens: torch.Tensor,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    all_token_ids: torch.Tensor,
    prefill_len: torch.Tensor,
    num_computed_tokens: torch.Tensor,
) -> None:
    mapping = _host(idx_mapping)
    starts = _host(query_start_loc)
    prefill = _host(prefill_len)
    computed = _host(num_computed_tokens)
    lookahead = torch.arange(next_prefill_tokens.shape[0])
    device = next_prefill_tokens.device

    for batch_idx in range(mapping.numel()):
        req = int(mapping[batch_idx])
        prompt_len = int(prefill[req])
        num_done = int(computed[req])
        if num_done >= prompt_len:
            continue
        start = int(starts[batch_idx])
        end = int(starts[batch_idx + 1])
        input_ids[start:end] = all_token_ids[req, num_done : num_done + end - start].to(
            input_ids.dtype
        )

        positions = num_done + (end - start) + lookahead
        keep = positions < prompt_len
        row = torch.zeros(
            lookahead.numel(), dtype=next_prefill_tokens.dtype, device=device
        )
        if bool(keep.any()):
            row[keep.to(device)] = all_token_ids[
                req, positions[keep].to(all_token_ids.device)
            ].to(row.dtype)
        next_prefill_tokens[:, req] = row


def prepare_pos_seq_lens(
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    pos: torch.Tensor,
    seq_lens: torch.Tensor,
) -> None:
    mapping = _host(idx_mapping)
    num_reqs = mapping.numel()
    # Under FULL CUDA/LPU graphs, query_start_loc is padded to
    # num_reqs_padded + 1 while idx_mapping holds only the real num_reqs rows.
    starts = _host(query_start_loc)[: num_reqs + 1]
    computed = _host(num_computed_tokens)
    lengths = starts[1:] - starts[:-1]

    offsets = _ragged(computed[mapping], starts)
    total = offsets.numel()
    pos[:total] = offsets.to(device=pos.device, dtype=pos.dtype)
    seq_lens[:num_reqs] = (computed[mapping] + lengths).to(
        device=seq_lens.device, dtype=seq_lens.dtype
    )
    if num_reqs < seq_lens.numel():
        seq_lens[num_reqs:] = 0


def combine_sampled_and_draft_tokens(
    input_ids: torch.Tensor,
    idx_mapping: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    prefill_len: torch.Tensor,
    draft_tokens: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_logits: int,
    num_new_sampled_tokens: int = 1,
) -> torch.Tensor:
    mapping = _host(idx_mapping)
    num_reqs = mapping.numel()
    starts = _host(query_start_loc)[: num_reqs + 1]
    seq = _host(seq_lens)[:num_reqs]
    prefill = _host(prefill_len)
    cu = _host(cu_num_logits)[: num_reqs + 1]
    lengths = cu[1:] - cu[:-1]
    logits_starts = starts[1:] - lengths

    logits_indices = torch.empty(num_logits, dtype=torch.int64, device=input_ids.device)
    total = int(lengths.sum())
    logits_indices[:total] = _ragged(logits_starts, cu).to(input_ids.device)

    for batch_idx in range(mapping.numel()):
        req = int(mapping[batch_idx])
        seq_len = int(seq[batch_idx])
        prompt_len = int(prefill[req])
        if seq_len <= prompt_len:
            continue
        count = int(lengths[batch_idx])
        query_end = int(starts[batch_idx + 1])
        # Keep prompt-tail slots intact; only rewrite generated-token slots.
        if num_new_sampled_tokens > 0 and seq_len - count >= prompt_len:
            input_ids[int(logits_starts[batch_idx])] = last_sampled_tokens[req].to(
                input_ids.dtype
            )
        num_draft = count - num_new_sampled_tokens
        if num_draft > 0:
            input_ids[query_end - num_draft : query_end] = draft_tokens[
                req, :num_draft
            ].to(input_ids.dtype)
    return logits_indices


def get_num_sampled_and_rejected(
    num_sampled: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_num_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    prefill_len: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mapping = _host(idx_mapping)
    num_reqs = mapping.numel()
    seq = _host(seq_lens)[:num_reqs]
    prefill = _host(prefill_len)[mapping]
    cu = _host(cu_num_logits)[: num_reqs + 1]

    # Chunked-prefill requests are not done prefillng and produce no token.
    chunked = seq < prefill
    counts = _host(num_sampled).clone()
    counts[chunked] = 0
    rejected = (cu[1:] - cu[:-1]) - counts
    rejected[chunked] = 0

    num_sampled.copy_(counts.to(device=num_sampled.device, dtype=num_sampled.dtype))
    num_rejected = torch.empty_like(num_sampled)
    num_rejected.copy_(
        rejected.to(device=num_rejected.device, dtype=num_rejected.dtype)
    )
    return num_sampled, num_rejected


def post_update(
    idx_mapping: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    output_bin_counts: torch.Tensor | None,
    sampled_tokens: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    query_start_loc: torch.Tensor | None,
    all_token_ids: torch.Tensor,
    total_len: torch.Tensor,
) -> None:
    mapping = _host(idx_mapping)
    computed = _host(num_computed_tokens)
    totals = _host(total_len)
    counts = _host(num_sampled)
    rejected = _host(num_rejected)
    starts = None if query_start_loc is None else _host(query_start_loc)

    for batch_idx in range(mapping.numel()):
        req = int(mapping[batch_idx])
        if req < 0:
            continue
        total = int(totals[req])
        count = int(counts[batch_idx])
        if count > 0:
            tokens = sampled_tokens[batch_idx, :count]
            last_sampled_tokens[req] = tokens[count - 1]
            total_len[req] = total + count
            all_token_ids[req, total : total + count] = tokens.to(all_token_ids.dtype)
            if output_bin_counts is not None:
                # index_add_ has no LPU kernel; a request samples a few tokens.
                for token in tokens.tolist():
                    output_bin_counts[req, token] += 1
        query_len = (
            0 if starts is None else int(starts[batch_idx + 1] - starts[batch_idx])
        )
        delta = query_len - int(rejected[batch_idx])
        if delta:
            num_computed_tokens[req] = int(computed[req]) + delta


def post_update_num_computed_tokens(
    idx_mapping: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> None:
    # index_add_ has no LPU kernel, and the request count is small.
    mapping = _host(idx_mapping)
    starts = _host(query_start_loc)
    for batch_idx in range(mapping.numel()):
        req = int(mapping[batch_idx])
        if req < 0:
            continue
        num_computed_tokens[req] += int(starts[batch_idx + 1] - starts[batch_idx])


def expand_idx_mapping(
    idx_mapping: torch.Tensor,
    total_num_logits: int,
    cu_num_logits: torch.Tensor,
    max_expand_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    mapping = _host(idx_mapping)
    cu = _host(cu_num_logits)[: mapping.numel() + 1]
    lengths = cu[1:] - cu[:-1]
    total = int(lengths.sum())

    expanded_idx_mapping = idx_mapping.new_empty(total_num_logits)
    expanded_local_pos = torch.empty(
        total_num_logits, dtype=torch.int32, device=idx_mapping.device
    )
    expanded_idx_mapping[:total] = torch.repeat_interleave(mapping, lengths).to(
        device=idx_mapping.device, dtype=idx_mapping.dtype
    )
    expanded_local_pos[:total] = (
        _ragged(torch.zeros_like(cu[:-1]), cu)
        .to(device=expanded_local_pos.device)
        .to(expanded_local_pos.dtype)
    )
    return expanded_idx_mapping, expanded_local_pos


_REPLACEMENTS = {
    "prepare_prefill_inputs": prepare_prefill_inputs,
    "prepare_pos_seq_lens": prepare_pos_seq_lens,
    "combine_sampled_and_draft_tokens": combine_sampled_and_draft_tokens,
    "get_num_sampled_and_rejected": get_num_sampled_and_rejected,
    "post_update": post_update,
    "post_update_num_computed_tokens": post_update_num_computed_tokens,
    "expand_idx_mapping": expand_idx_mapping,
}


def patch_input_batch() -> None:
    """Route the V2 input-batch kernels to their PyTorch replacements."""
    if _PATCHED:
        return
    import vllm.v1.worker.gpu.input_batch as _input_batch

    replacements = {
        name: (getattr(_input_batch, name), fn) for name, fn in _REPLACEMENTS.items()
    }
    install_shim(
        globals(),
        bindings=[(_input_batch, name, fn) for name, (_, fn) in replacements.items()],
        replacements=replacements,
    )
