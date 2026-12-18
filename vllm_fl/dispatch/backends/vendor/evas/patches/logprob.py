# Copyright (c) 2026 BAAI. All rights reserved.
"""Pure-torch replacement for the V2 logprob kernels.

``v1/worker/gpu/sample/logprob.py`` has three Triton kernels: the top-k
log-softmax, the token-rank counter, and the custom-token-id filler.  All three
fail in flagtree's Triton-to-EMITC path on LPU (``arith.select`` operand must be
bool-like, got i8), and V2 warmup compiles the logprob path even though the
warmup request itself asks for none -- the decode step does set ``logprobs=5``,
so the failure lands at engine startup.

The replacements keep the upstream shape and dtype contract:

* ``compute_token_logprobs`` -- fp32 max, fp32 log-sum-exp, gather at the
  requested ids; the full ``[batch, vocab]`` logprob tensor is still never
  materialised.
* ``compute_topk_scores`` -- same fast path (sampled token + top-k ids) and
  same custom-token-id path, including the padded column matrix and its
  validity mask.
* token ranks -- one comparison-and-count per row.

The max in the first pass is taken in fp32 rather than in the logits dtype;
that is at least as accurate as the kernel and keeps a single rounding path.
"""

from __future__ import annotations

import torch

from vllm.v1.outputs import LogprobsTensors

from ._patch_utils import is_patched, mark_patched, rebind, record_binding


def compute_token_logprobs(
    logits: torch.Tensor, token_ids: torch.Tensor
) -> torch.Tensor:
    """Log-softmax at ``token_ids`` without materialising the full matrix."""
    logits_f = logits.to(torch.float32)
    max_val = logits_f.max(dim=-1, keepdim=True).values
    lse = torch.log(torch.exp(logits_f - max_val).sum(dim=-1, keepdim=True))
    # LPU has no int64 clamp; bound the ids in int32, then widen for gather.
    vocab = logits_f.shape[-1]
    ids = torch.clamp(token_ids.to(torch.int32), 0, vocab - 1).to(torch.int64)
    picked = logits_f.gather(-1, ids)
    return picked - max_val - lse


def _fill_logprob_token_ids(
    sampled_token_ids: torch.Tensor,
    topk_token_ids: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    logprob_token_ids_state,
    num_logprobs: int,
    num_cols: int,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the ``[batch, 1 + num_cols]`` id matrix and its validity mask.

    Column 0 is always the sampled token.  The rest come from the request's
    custom token ids when it declared any, and from the top-k ids otherwise.
    """
    out = sampled_token_ids.new_zeros((batch_size, 1 + num_cols))
    valid = torch.zeros(out.shape, dtype=torch.bool, device=out.device)
    out[:, 0] = sampled_token_ids
    valid[:, 0] = True

    mapping = expanded_idx_mapping.tolist()
    counts = logprob_token_ids_state.num_token_ids.np
    rows = sorted(set(mapping))
    row_index = {r: i for i, r in enumerate(rows)}
    custom_rows = logprob_token_ids_state.token_ids.gpu[rows].tolist() if rows else []
    topk_rows = topk_token_ids.tolist() if num_logprobs > 0 else None

    for batch_idx, req_state_idx in enumerate(mapping):
        num_custom = int(counts[req_state_idx])
        if num_custom > 0:
            values = custom_rows[row_index[req_state_idx]][:num_custom]
        else:
            values = topk_rows[batch_idx][:num_logprobs] if topk_rows else []
        if not values:
            continue
        width = len(values)
        out[batch_idx, 1 : 1 + width] = torch.tensor(
            values, dtype=out.dtype, device=out.device
        )
        valid[batch_idx, 1 : 1 + width] = True
    return out, valid


def compute_topk_scores(
    logits: torch.Tensor,
    num_logprobs: int,
    sampled_token_ids: torch.Tensor,
    cu_num_logits: list[int] | torch.Tensor | None = None,
    logprob_token_ids_state=None,
    expanded_idx_mapping: torch.Tensor | None = None,
    max_per_req_token_ids: int = 0,
    logits_mode: bool = False,
) -> LogprobsTensors:
    """Torch version of the upstream ``compute_topk_scores``."""
    assert num_logprobs >= 0
    batch_size = logits.shape[0]

    if max_per_req_token_ids == 0:
        logprob_token_ids = sampled_token_ids.unsqueeze(-1)
        if num_logprobs > 0:
            topk_indices = torch.topk(logits, num_logprobs, dim=-1).indices
            logprob_token_ids = torch.cat((logprob_token_ids, topk_indices), dim=1)
        if logits_mode:
            scores = logits.gather(-1, logprob_token_ids.to(torch.int64)).to(
                torch.float32
            )
        else:
            scores = compute_token_logprobs(logits, logprob_token_ids)
    else:
        assert logprob_token_ids_state is not None
        assert expanded_idx_mapping is not None
        if num_logprobs > 0:
            topk_token_ids = torch.topk(logits, num_logprobs, dim=-1).indices
            topk_token_ids = topk_token_ids.to(torch.int32)
        else:
            # Placeholder only; no top-k column is read when num_logprobs == 0.
            topk_token_ids = logprob_token_ids_state.token_ids.gpu
        num_cols = max(num_logprobs, max_per_req_token_ids)
        logprob_token_ids, valid_mask = _fill_logprob_token_ids(
            sampled_token_ids,
            topk_token_ids,
            expanded_idx_mapping,
            logprob_token_ids_state,
            num_logprobs,
            num_cols,
            batch_size,
        )
        if logits_mode:
            scores = logits.gather(-1, logprob_token_ids.to(torch.int64)).to(
                torch.float32
            )
        else:
            scores = compute_token_logprobs(logits, logprob_token_ids)
        scores = scores.masked_fill(~valid_mask, float("-inf"))

    # int32 accumulator: a default bool reduce asks for int64 output, whose
    # FlagGems kernel stores an i64 scalar that the EVAS compiler rejects
    # (graph-arm engine init dies in warmup_kernels). Counts fit int32 by
    # construction; the guard in sum_dtype_guard covers every other caller.
    token_ranks = (
        (logits >= sampled_token_ids.unsqueeze(-1))
        .sum(dim=-1, dtype=torch.int32)
        .to(torch.int64)
    )
    is_tensor = isinstance(cu_num_logits, torch.Tensor)
    return LogprobsTensors(
        logprob_token_ids=logprob_token_ids,
        logprobs=scores,
        selected_token_ranks=token_ranks,
        cu_num_generated_tokens=None if is_tensor else cu_num_logits,
        cu_num_generated_tokens_tensor=cu_num_logits if is_tensor else None,
    )


def get_prompt_logprobs_token_ids(
    num_tokens: int,
    query_start_loc: torch.Tensor,
    idx_mapping: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    all_token_ids: torch.Tensor,
) -> torch.Tensor:
    """Gather each scheduled prompt token's target id, shifted by one.

    The kernel walks the query window of every request and reads
    ``all_token_ids[req, num_computed + 1 + i]``; the shift exists because the
    logprob of position ``p`` is scored at the logits of ``p - 1``.
    """
    token_ids = torch.empty(num_tokens, dtype=torch.int64, device=idx_mapping.device)
    starts = query_start_loc.tolist()
    mapping = idx_mapping.tolist()
    computed = num_computed_tokens.tolist()
    for batch_idx, req_state_idx in enumerate(mapping):
        start = starts[batch_idx]
        width = starts[batch_idx + 1] - start
        if width <= 0:
            continue
        base = computed[req_state_idx] + 1
        token_ids[start : start + width] = all_token_ids[
            req_state_idx, base : base + width
        ].to(torch.int64)
    return token_ids


def patch_logprob() -> None:
    """Install the torch logprob paths (idempotent)."""
    from vllm.v1.worker.gpu.sample import logprob as module
    from vllm.v1.worker.gpu.sample import prompt_logprob as prompt_module

    original_token = module.compute_token_logprobs
    if is_patched(original_token, "_evas_torch"):
        return

    original_topk = module.compute_topk_scores
    original_prompt = prompt_module.get_prompt_logprobs_token_ids
    mark_patched(compute_token_logprobs, "_evas_torch")
    mark_patched(compute_topk_scores, "_evas_torch")
    mark_patched(get_prompt_logprobs_token_ids, "_evas_torch")
    record_binding(module, "compute_token_logprobs")
    module.compute_token_logprobs = compute_token_logprobs
    record_binding(module, "compute_topk_scores")
    module.compute_topk_scores = compute_topk_scores
    record_binding(prompt_module, "get_prompt_logprobs_token_ids")
    prompt_module.get_prompt_logprobs_token_ids = get_prompt_logprobs_token_ids
    rebind(
        {
            "compute_token_logprobs": (original_token, compute_token_logprobs),
            "compute_topk_scores": (original_topk, compute_topk_scores),
            "get_prompt_logprobs_token_ids": (
                original_prompt,
                get_prompt_logprobs_token_ids,
            ),
        }
    )
