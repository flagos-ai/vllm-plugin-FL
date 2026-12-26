# Copyright (c) 2026 BAAI. All rights reserved.
"""Pure-torch replacement for the V2 bad-words kernel.

``v1/worker/gpu/sample/bad_words.py::_bad_words_kernel`` does not lower on LPU
(``PassManager::run failed`` in ``triton_to_evas``).  V2 warmup launches it
even though no request declares bad words, so the failure lands at engine
startup rather than at first use.

Skip empty logits or a nonpositive bad-word limit. Otherwise, copy metadata
and draft inputs to the host and fetch history for every mapped request.
Mask a word's final token with -inf when its prefix matches the generated
suffix. Draft history starts at local index 1 in input_ids because index 0
holds the last committed token.

Restore condition: reinstall the upstream bad-words kernel once the EVAS
Triton backend compiles it, and re-run the contract probe.
"""

from __future__ import annotations

import torch

from ._patch_utils import is_patched
from ._torch_shim import install_shim


def apply_bad_words(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    bad_word_token_ids: torch.Tensor,
    bad_word_offsets: torch.Tensor,
    num_bad_words: torch.Tensor,
    all_token_ids: torch.Tensor,
    prompt_len: torch.Tensor,
    total_len: torch.Tensor,
    input_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    max_num_bad_words: int,
) -> None:
    """Mask ``logits`` in place where a bad word completes."""
    if logits.numel() == 0 or max_num_bad_words <= 0:
        return

    mapping = expanded_idx_mapping.tolist()
    positions = expanded_local_pos.tolist()
    counts = num_bad_words.tolist()
    prompts = prompt_len.tolist()
    totals = total_len.tolist()
    offsets = bad_word_offsets.tolist()
    words = bad_word_token_ids.tolist()
    inputs = input_ids.tolist()

    rows = sorted({r for r in mapping})
    history = all_token_ids[rows].tolist()
    row_index = {r: i for i, r in enumerate(rows)}

    hits: list[tuple[int, int]] = []
    for token_idx, req_state_idx in enumerate(mapping):
        count = counts[req_state_idx]
        if count <= 0:
            continue
        pos = positions[token_idx]
        first_pos = token_idx - pos
        prompt = prompts[req_state_idx]
        output_len = totals[req_state_idx] - prompt
        effective_len = output_len + pos
        hist = history[row_index[req_state_idx]]
        req_offsets = offsets[req_state_idx]
        req_words = words[req_state_idx]

        for bw in range(count):
            start = req_offsets[bw]
            end = req_offsets[bw + 1]
            if end <= start:
                continue
            prefix_len = end - start - 1
            if prefix_len > effective_len:
                continue
            matched = True
            for i in range(prefix_len):
                actual_pos = effective_len - prefix_len + i
                if actual_pos >= output_len:
                    actual = inputs[first_pos + (actual_pos - output_len) + 1]
                else:
                    actual = hist[prompt + actual_pos]
                if req_words[start + i] != actual:
                    matched = False
                    break
            if matched:
                hits.append((token_idx, req_words[end - 1]))

    if not hits:
        return
    row_ids = torch.tensor([h[0] for h in hits], dtype=torch.long, device=logits.device)
    col_ids = torch.tensor([h[1] for h in hits], dtype=torch.long, device=logits.device)
    logits[row_ids, col_ids] = -float("inf")


def patch_bad_words() -> None:
    """Install the torch bad-words path (idempotent)."""
    from vllm.v1.worker.gpu.sample import bad_words as module

    original = module.apply_bad_words
    if is_patched(original, "_evas_torch"):
        return

    install_shim(
        globals(),
        bindings=[(module, "apply_bad_words", apply_bad_words)],
        markers=[(apply_bad_words, "_evas_torch")],
        replacements={"apply_bad_words": (original, apply_bad_words)},
    )
