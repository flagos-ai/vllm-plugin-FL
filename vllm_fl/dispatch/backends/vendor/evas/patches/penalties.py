# Copyright (c) 2026 BAAI. All rights reserved.
"""Device-side replacements for the V2 penalties kernels.

``vllm/v1/worker/gpu/sample/penalties.py`` keeps per-request token statistics
with Triton kernels.  The Triton kernels fail to compile on LPU, so the penalty
pass is rebuilt from aten ops on the device: it keeps the logits on the LPU
instead of copying each vocabulary row to the host and back.  ``bincount``
still builds the initial per-request statistics on the host because it runs
only for newly added requests.

Restore condition: reinstall the upstream penalties kernels once the EVAS
Triton backend compiles them, and re-run the contract probe.
"""

from __future__ import annotations

import numpy as np
import torch

from ._torch_shim import install_shim

_PATCHED = False

_BITS_PER_WORD = 32


def _host(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.cpu().long()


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
    if num_tokens == 0:
        return
    device = logits.device
    mapping = expanded_idx_mapping.to(torch.long)
    repetition = repetition_penalty[mapping].float()
    frequency = frequency_penalty[mapping].float()
    presence = presence_penalty[mapping].float()
    counts = output_bin_counts[mapping].float()

    # Counts include the draft tokens sitting before this row in the request.
    positions = expanded_local_pos.to(torch.int32)
    max_pos = int(positions.max().item())
    if max_pos:
        # LPU scatter_add requires int32 indices; desktop CPU aten wants int64.
        idx_dtype = torch.int32 if device.type == "lpu" else torch.int64
        row_ids = torch.arange(num_tokens, device=device, dtype=idx_dtype)
        src = row_ids - positions.to(idx_dtype) + 1
        for k in range(max_pos):
            valid = positions > k
            src_k = (src + k).clamp_(0, num_tokens - 1)
            tokens = token_ids[src_k].to(idx_dtype).unsqueeze(1)
            counts.scatter_add_(1, tokens, valid.float().unsqueeze(1))
    seen = counts > 0

    logits_f = logits.float()
    if bool((repetition != 1.0).any().item()):
        # The SDK rejects bitwise right shift, so unpack the int32 mask word by
        # word with an explicit bit-mask instead of a shift.
        words = prompt_bin_mask[mapping].to(torch.int32)
        bit_masks = torch.tensor(
            [1 << i for i in range(_BITS_PER_WORD - 1)]
            + [-(1 << (_BITS_PER_WORD - 1))],
            dtype=torch.int32,
            device=device,
        )
        in_prompt = (
            ((words.unsqueeze(-1) & bit_masks) != 0)
            .reshape(num_tokens, -1)[:, :vocab_size]
            .to(torch.bool)
        )
        scale = torch.where(
            in_prompt | seen,
            repetition[:, None],
            torch.ones((), dtype=torch.float32, device=device),
        )
        logits_f = logits_f * torch.where(logits_f > 0, 1.0 / scale, scale)
    logits_f = logits_f - frequency[:, None] * counts
    logits_f = logits_f - presence[:, None] * seen.float()
    logits.copy_(logits_f.to(logits.dtype))


def patch_penalties() -> None:
    """Route the V2 penalties kernels to their PyTorch replacements."""
    if _PATCHED:
        return
    import vllm.v1.worker.gpu.sample.penalties as _penalties

    replacements = {
        "bincount": (_penalties.bincount, bincount),
        "apply_penalties": (_penalties.apply_penalties, apply_penalties),
    }
    install_shim(
        globals(),
        bindings=[
            (_penalties, "bincount", bincount),
            (_penalties, "apply_penalties", apply_penalties),
        ],
        replacements=replacements,
    )
