# Copyright (c) 2026 BAAI. All rights reserved.
"""PyTorch replacement for the V2 grammar bitmask kernel.

``vllm/v1/worker/gpu/structured_outputs.py`` masks disallowed tokens with a
Triton kernel.  The bitmask already arrives on the host as a numpy array, so the
replacement resolves the rows there and masks the logits in place.
"""

from __future__ import annotations

import torch

from ._patch_utils import rebind, unpack_bits

_PATCHED = False


def _apply_grammar_bitmask_lpu(
    self,
    logits: torch.Tensor,
    input_batch,
    grammar_req_ids: list[str],
    grammar_bitmask,
) -> None:
    if not grammar_req_ids:
        return
    # The 0.36 scheduler reserves a fixed stride per grammar request.
    # Adaptive verification can shorten the range of logits for each row.
    by_id = {req_id: i for i, req_id in enumerate(input_batch.req_ids)}
    mapping = [
        by_id[req_id] * self.mask_stride + position
        for req_id in grammar_req_ids
        for position in range(self.mask_stride)
    ]
    assert grammar_bitmask.shape[0] == len(mapping)
    cu_num_logits = input_batch.cu_num_logits.tolist()
    vocab_size = logits.shape[-1]

    for mask_idx, mapped in enumerate(mapping):
        req_idx, position = divmod(mapped, self.mask_stride)
        if position >= cu_num_logits[req_idx + 1] - cu_num_logits[req_idx]:
            continue
        allowed = unpack_bits(grammar_bitmask[mask_idx], vocab_size)
        blocked = torch.from_numpy(~allowed).to(logits.device)
        logits[cu_num_logits[req_idx] + position].masked_fill_(
            blocked, float("-inf")
        )


def patch_structured_output() -> None:
    """Route the V2 grammar bitmask kernel to its PyTorch replacement."""
    if _PATCHED:
        return
    import vllm.v1.worker.gpu.structured_outputs as _structured

    previous = _structured.StructuredOutputsWorker.apply_grammar_bitmask
    _structured.StructuredOutputsWorker.apply_grammar_bitmask = (
        _apply_grammar_bitmask_lpu
    )
    rebind({"apply_grammar_bitmask": (previous, _apply_grammar_bitmask_lpu)})
    globals()["_PATCHED"] = True
