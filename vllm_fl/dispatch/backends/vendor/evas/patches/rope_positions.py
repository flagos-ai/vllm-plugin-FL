# Copyright (c) 2026 BAAI. All rights reserved.
"""PyTorch replacement for the V2 MRoPE position scatter on LPU.

The kernel's int64 request-index load does not compile; the state is
request-scale, so the update runs on the host and copies row slices.

Restore condition: reinstall the upstream kernel once the EVAS Triton backend
lowers its int64 request-index load, and re-run the contract probe.
"""

from __future__ import annotations

import torch

from ._torch_shim import install_shim

_PATCHED = False


def prepare_positions(
    self,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    prefill_lens: torch.Tensor,
    num_computed_tokens: torch.Tensor,
) -> None:
    """Write each request's token positions, mirroring the upstream kernel.

    Prefill requests copy their staged per-dimension positions; decode
    requests take ``num_computed + offset + delta``.  Only the slice that
    belongs to a batch row is written, so stale ids outside it survive as
    they do upstream.  ``prefill_delta.np`` is the source of truth that the
    kernel's ``.gpu`` mirror was last copied from.
    """
    mapping = idx_mapping.cpu().long()
    starts = query_start_loc.cpu().long()
    prefill_lens_cpu = prefill_lens.cpu().long()
    num_computed_cpu = num_computed_tokens.cpu().long()
    deltas = self.prefill_delta.np
    prefill_positions = self.prefill_positions.gpu
    positions = self.positions
    num_dims = self.num_dims

    for batch_idx in range(mapping.numel()):
        req = int(mapping[batch_idx])
        if req < 0:
            # Only reachable for padded rows, where the upstream kernel would
            # index before the buffer; such rows carry no tokens.
            continue
        start = int(starts[batch_idx])
        end = int(starts[batch_idx + 1])
        query_len = end - start
        if query_len <= 0:
            continue
        num_computed = int(num_computed_cpu[req])
        delta = int(deltas[req])

        if num_computed < int(prefill_lens_cpu[req]):
            block = prefill_positions[
                req * num_dims : (req + 1) * num_dims,
                num_computed : num_computed + query_len,
            ]
            positions[:, start:end].copy_(block.to(torch.int64))
        else:
            offsets = torch.arange(
                num_computed, num_computed + query_len, dtype=torch.int64
            )
            positions[:, start:end].copy_(
                (offsets + delta).unsqueeze(0).expand(num_dims, query_len)
            )


def patch_rope_positions() -> None:
    """Route ``RopeState.prepare_positions`` to the PyTorch replacement."""
    if _PATCHED:
        return
    from vllm.v1.worker.gpu.mm.rope import RopeState

    original = RopeState.prepare_positions
    install_shim(
        globals(),
        bindings=[(RopeState, "prepare_positions", prepare_positions)],
        replacements={"prepare_positions": (original, prepare_positions)},
    )
