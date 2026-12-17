# Copyright (c) 2026 BAAI. All rights reserved.
"""PyTorch replacements for the V2 penalties kernels.

``vllm/v1/worker/gpu/sample/penalties.py`` keeps per-request token statistics
with Triton kernels.  Both replacements run on the host: the statistics are only
built for requests that actually set a penalty, and one request's counts fit in
a single vocabulary-sized row.
"""

from __future__ import annotations

import numpy as np
import torch

from ._patch_utils import rebind, unpack_bits, record_binding

_PATCHED = False

_BITS_PER_WORD = 32


def _host(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.cpu().long()


def _host_float(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.cpu().float()


def bincount(
    expanded_idx_mapping: torch.Tensor,
    all_token_ids: torch.Tensor,
    prompt_len: torch.Tensor,
    prefill_len: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
    max_prefill_len: int,
) -> None:
    """Rebuild the prompt bitmask and the generated-token counts of each request."""
    rows = _host(expanded_idx_mapping)
    prompts = _host(prompt_len)
    prefills = _host(prefill_len)
    device = prompt_bin_mask.device

    prompt_bin_mask[rows.to(device)] = 0
    output_bin_counts[rows.to(device)] = 0

    for req in rows.tolist():
        prompt = int(prompts[req])
        prefill = int(prefills[req])
        if prompt > 0:
            tokens = all_token_ids[req, :prompt].long().cpu().numpy()
            words = np.zeros(prompt_bin_mask.shape[1], dtype=np.uint32)
            bits = (1 << (tokens % _BITS_PER_WORD)).astype(np.uint32)
            np.bitwise_or.at(words, tokens // _BITS_PER_WORD, bits)
            prompt_bin_mask[req] = torch.from_numpy(words.view(np.int32)).to(device)
        if prefill > prompt:
            tokens = all_token_ids[req, prompt:prefill].long().cpu().numpy()
            counts = np.bincount(tokens, minlength=output_bin_counts.shape[1])
            output_bin_counts[req] = torch.from_numpy(counts.astype(np.int32)).to(
                device
            )


def apply_penalties(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    token_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    repetition_penalty: torch.Tensor,
    frequency_penalty: torch.Tensor,
    presence_penalty: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
) -> None:
    num_tokens, vocab_size = logits.shape
    mapping = _host(expanded_idx_mapping)
    positions = _host(expanded_local_pos)
    repetitions = _host_float(repetition_penalty)
    frequencies = _host_float(frequency_penalty)
    presences = _host_float(presence_penalty)

    for token_idx in range(num_tokens):
        req = int(mapping[token_idx])
        repetition = float(repetitions[req])
        frequency = float(frequencies[req])
        presence = float(presences[req])
        if repetition == 1.0 and frequency == 0.0 and presence == 0.0:
            continue

        # Counts include the draft tokens sitting before this row in the request.
        pos = int(positions[token_idx])
        start = token_idx - pos
        counts = output_bin_counts[req].float().cpu()
        if pos:
            for token in token_ids[start + 1 : start + 1 + pos].long().tolist():
                counts[token] += 1
        seen = counts > 0

        row = logits[token_idx].float().cpu()
        if repetition != 1.0:
            # Only tokens already seen in the prompt or the output are penalized.
            in_prompt = torch.from_numpy(
                unpack_bits(prompt_bin_mask[req].cpu(), vocab_size)
            )
            scale = torch.where(
                in_prompt | seen, torch.tensor(repetition), torch.ones(())
            )
            row = row * torch.where(row > 0, 1.0 / scale, scale)
        if frequency:
            row -= frequency * counts
        if presence:
            row -= presence * seen.float()
        logits[token_idx] = row.to(logits.dtype)


def patch_penalties() -> None:
    """Route the V2 penalties kernels to their PyTorch replacements."""
    global _PATCHED
    if _PATCHED:
        return
    import vllm.v1.worker.gpu.sample.penalties as _penalties

    replacements = {
        "bincount": (_penalties.bincount, bincount),
        "apply_penalties": (_penalties.apply_penalties, apply_penalties),
    }
    record_binding(_penalties, "bincount")
    _penalties.bincount = bincount
    record_binding(_penalties, "apply_penalties")
    _penalties.apply_penalties = apply_penalties
    rebind(replacements)
    _PATCHED = True
