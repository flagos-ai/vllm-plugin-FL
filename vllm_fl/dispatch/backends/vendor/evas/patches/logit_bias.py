# Copyright (c) 2026 BAAI. All rights reserved.
"""Pure-torch replacement for the V2 logit-bias kernel.

``v1/worker/gpu/sample/logit_bias.py::_bias_kernel`` does not compile for LPU:
it starts with an i64 scalar load the SDK rejects, and after narrowing that the
flagtree Triton-to-linalg lowering still fails on an ``arith.select`` with an
i8 condition. The replacement processes one row per scheduled token.

Semantics are carried over one-for-one:

* ``allowed_token_ids`` -- save the allowed logits, set the whole row to
  ``-inf``, then restore the saved values.
* ``logit_bias`` -- add the bias to the listed token ids.
* ``min_tokens`` -- while ``pos + 1 < min_len``, set the stop token ids to
  ``-inf``; put the finite stop logits back if masking left the row with no
  finite value at all.

Restore condition: reinstall the upstream logit-bias kernel once the EVAS
Triton backend compiles it, and re-run the contract probe.
"""

from __future__ import annotations

import torch

from ._patch_utils import is_patched
from ._torch_shim import install_shim

_NEG_INF = float("-inf")


def _ids(tensor: torch.Tensor) -> torch.Tensor:
    """Index tensors for LPU: int32 only, never int64."""
    return tensor.to(torch.int32)


def apply_logit_bias(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    pos: torch.Tensor,
    num_allowed_token_ids: torch.Tensor,
    allowed_token_ids: torch.Tensor,
    num_logit_bias: torch.Tensor,
    logit_bias_token_ids: torch.Tensor,
    logit_bias: torch.Tensor,
    min_lens: torch.Tensor,
    num_stop_token_ids: torch.Tensor,
    restore_when_all_masked: torch.Tensor,
    stop_token_ids: torch.Tensor,
    check_all_masked_rows: bool = False,
) -> None:
    """Apply allowed-token masks, logit bias and min-token masks in place."""
    num_tokens = logits.shape[0]
    if num_tokens == 0:
        return

    # Copy each scalar array to the host once to avoid per-row synchronization.
    rows = expanded_idx_mapping[:num_tokens].to("cpu").tolist()
    positions = pos[:num_tokens].to("cpu").tolist()
    n_allowed = num_allowed_token_ids.to("cpu").tolist()
    n_bias = num_logit_bias.to("cpu").tolist()
    n_stop = num_stop_token_ids.to("cpu").tolist()
    min_len = min_lens.to("cpu").tolist()
    restore = restore_when_all_masked.to("cpu").tolist()

    for token_idx, req_state_idx in enumerate(rows):
        row = logits[token_idx]

        count = n_allowed[req_state_idx]
        if count > 0:
            ids = _ids(allowed_token_ids[req_state_idx, :count])
            saved = row.index_select(0, ids)
            row.fill_(_NEG_INF)
            row.index_copy_(0, ids, saved)

        count = n_bias[req_state_idx]
        if count > 0:
            ids = _ids(logit_bias_token_ids[req_state_idx, :count])
            try:
                row.index_copy_(
                    0, ids, row.index_select(0, ids) + logit_bias[req_state_idx, :count]
                )
            except RuntimeError:
                import logging

                logging.getLogger(__name__).error(
                    "evas logit_bias: row=%d req=%d count=%d ids[%d..%d] "
                    "vocab=%d logits=%s%s bias=%s%s ids_dtype=%s",
                    token_idx, req_state_idx, count,
                    int(ids.min()), int(ids.max()), row.shape[0],
                    tuple(logits.shape), tuple(logits.stride()),
                    tuple(logit_bias.shape), tuple(logit_bias.stride()),
                    ids.dtype,
                )
                raise

        count = n_stop[req_state_idx]
        if count > 0 and positions[token_idx] + 1 < min_len[req_state_idx]:
            ids = _ids(stop_token_ids[req_state_idx, :count])
            if check_all_masked_rows and restore[req_state_idx]:
                saved = row.index_select(0, ids)
                row.index_fill_(0, ids, _NEG_INF)
                if not bool(torch.isfinite(row).any()):
                    keep = torch.isfinite(saved)
                    row.index_copy_(0, ids[keep], saved[keep])
            else:
                row.index_fill_(0, ids, _NEG_INF)


def patch_logit_bias() -> None:
    """Install the torch logit-bias path (idempotent)."""
    from vllm.v1.worker.gpu.sample import logit_bias as module

    original = module.apply_logit_bias
    if is_patched(original, "_evas_torch"):
        return

    install_shim(
        globals(),
        bindings=[(module, "apply_logit_bias", apply_logit_bias)],
        markers=[(apply_logit_bias, "_evas_torch")],
        replacements={"apply_logit_bias": (original, apply_logit_bias)},
    )
