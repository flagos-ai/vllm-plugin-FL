# Copyright (c) 2026 BAAI. All rights reserved.
"""PyTorch replacement for the V2 grammar bitmask kernel.

``vllm/v1/worker/gpu/structured_outputs.py`` masks disallowed tokens with a
Triton kernel.  The bitmask already arrives on the host as a numpy array, so the
replacement resolves the rows there and masks the logits in place.

Restore condition: reinstall the upstream grammar bitmask kernel once the EVAS
Triton backend compiles it, and re-run the contract probe.
"""

from __future__ import annotations

import re
import sys

import torch

from ._patch_utils import unpack_bits
from ._torch_shim import install_shim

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
    from vllm.v1.worker.gpu.structured_outputs import _build_grammar_mapping

    mapping = _build_grammar_mapping(
        input_batch.req_ids,
        grammar_req_ids,
        input_batch.cu_num_logits_np,
        input_batch.num_draft_tokens_per_req,
        self.num_bonus_tokens,
        self.mask_stride,
    )
    cu_num_logits = input_batch.cu_num_logits.tolist()
    vocab_size = logits.shape[-1]

    for mask_idx, mapped in enumerate(mapping):
        req_idx, position = divmod(mapped, self.mask_stride)
        if position >= cu_num_logits[req_idx + 1] - cu_num_logits[req_idx]:
            continue
        allowed = unpack_bits(grammar_bitmask[mask_idx], vocab_size)
        blocked = torch.from_numpy(~allowed).to(logits.device)
        logits[cu_num_logits[req_idx] + position].masked_fill_(blocked, float("-inf"))


def _ensure_re_compat_modules() -> None:
    """Alias Python 3.10 sre_* modules as re._constants / re._parser for vLLM.

    Restore condition: drop once image Python >= 3.11 or vLLM backend_outlines
    supports Python 3.10.
    """
    if sys.version_info >= (3, 11):
        return
    if hasattr(re, "_constants") and hasattr(re, "_parser"):
        return
    import sre_constants
    import sre_parse

    re._constants = sre_constants  # type: ignore[attr-defined]
    re._parser = sre_parse  # type: ignore[attr-defined]
    sys.modules["re._constants"] = sre_constants
    sys.modules["re._parser"] = sre_parse


def patch_structured_output() -> None:
    """Route the V2 grammar bitmask kernel to its PyTorch replacement."""
    _ensure_re_compat_modules()
    if _PATCHED:
        return
    import vllm.v1.worker.gpu.structured_outputs as _structured

    previous = _structured.StructuredOutputsWorker.apply_grammar_bitmask
    install_shim(
        globals(),
        bindings=[
            (
                _structured.StructuredOutputsWorker,
                "apply_grammar_bitmask",
                _apply_grammar_bitmask_lpu,
            )
        ],
        replacements={"apply_grammar_bitmask": (previous, _apply_grammar_bitmask_lpu)},
    )
