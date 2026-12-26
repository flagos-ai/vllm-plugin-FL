# Copyright (c) 2026 BAAI. All rights reserved.
"""V2 Mamba align postprocess for LPU.

``postprocess_mamba_fused_kernel`` (``vllm/v1/worker/mamba_utils.py:369``)
re-checkpoints each request's Mamba state after a sampled step.  The kernel
reaches memory through **i64 scalar memory values**: it loads block-table
addresses and state base addresses from device arrays and casts them to
pointers, and it indexes the block table with an i64 load.

EVAS rejects i64 scalar memory values outright -- not only loads used as
offsets, but *every* i64 scalar memory value.  A five-case minimal probe shows identical
``PassManager::run failed`` diagnostics for: i64 load used as an element
offset, i64 load stored back unchanged, i64 load narrowed with an explicit
``.to(tl.int32)`` (so index narrowing cannot help), i64 load used as a base
address, and a *pure i64 constant store* with no load at all.  The kernel's
``block_table_ptrs`` / ``state_base_addrs`` arguments are genuine 64-bit
addresses, so no in-kernel cast can preserve them either.

This patch therefore reuses the existing LPU path: the align copy plan built
by ``patches/mamba_precopy.py`` (one ``(block table, [(state tensor, kind,
conv-first, width)])`` list per Mamba group, from the owning tensors) and its
``_copy_entry`` copy body.  Only the decisions run here, mirroring the kernel:

  running = new_computed - accepted + 1
  aligned = (new_computed // block_size) * block_size
  needs_copy = aligned >= running          (otherwise skip)
  bias    = aligned - running
  dest    = aligned // block_size - 1
  if src == dest:  accepted := 1           (then skip when bias == 0)
  copy: temporal state  <- block table row[src_col + bias]
        conv state      <- row[src_col], window shifted by ``bias`` tokens

Rows are request-state slots resolved through ``idx_mapping`` (``-1`` skips),
and the block tables are the persistent per-group tables the plan already
holds.  Decisions need the small per-request vectors on the host (one gather),
so each sampled step costs a few small D2H reads plus one H2D of the accepted
vector; the copies themselves are the same whole-window tensor ops the
precopy patch uses, so they carry the same LPU staging cost per op.

Only the align/spec-decode postprocess path is replaced; the non-align path
does not call this kernel.  Restore condition: hand the kernel back once EVAS
preserves i64 scalar memory values (micro-probe cases A-E all pass), and
re-run the contract probe.
"""

from __future__ import annotations

import logging

import torch

from ._patch_utils import is_patched
from ._torch_shim import install_shim

logger = logging.getLogger(__name__)

_PATCHED = False


def _decide(
    slots,
    accepted,
    src_cols,
    new_computed,
    block_size,
):
    """Kernel decision logic on host values; returns (resets, copies)."""
    resets = []
    copies = []
    for slot, accepted_i, src_col, nc in zip(slots, accepted, src_cols, new_computed):
        if slot < 0:
            continue
        running = nc - accepted_i + 1
        aligned = (nc // block_size) * block_size
        if aligned < running:
            continue
        bias = aligned - running
        dest = aligned // block_size - 1
        if dest < 0:
            # Unreachable while running >= 1; the kernel would index the block
            # table from the end, which has no sound meaning.
            raise ValueError(
                f"evas mamba postprocess: dest column {dest} for slot {slot} "
                f"(new_computed={nc}, accepted={accepted_i})"
            )
        if src_col < 0:
            raise ValueError(
                f"evas mamba postprocess: negative source column {src_col} for "
                f"slot {slot}; the align preprocess must seed it"
            )
        if src_col == dest:
            resets.append(slot)
            if bias == 0:
                continue
        copies.append((slot, src_col, dest, bias))
    return resets, copies


def _postprocess_align(
    self,
    num_reqs: int,
    num_accepted_tokens_gpu: torch.Tensor,
    state_idx_gpu: torch.Tensor,
    new_num_computed_tokens_gpu: torch.Tensor,
    idx_mapping: torch.Tensor | None,
) -> None:
    if num_reqs == 0 or not self.is_initialized:
        return
    plan = getattr(self, "_evas_precopy_plan", None)
    if plan is None:
        raise RuntimeError(
            "evas mamba postprocess align needs the precopy plan; is "
            "patches/mamba_precopy applied?"
        )
    from . import mamba_precopy as MP

    if idx_mapping is None:
        slots = list(range(num_reqs))
    else:
        slots = idx_mapping[:num_reqs].detach().cpu().long().tolist()
    # Index small per-request state vectors on the host to avoid LPU's
    # int64 index_tensor assert on 1-D double-die tensors.
    safe_idx = torch.tensor([s if s >= 0 else 0 for s in slots], dtype=torch.int64)
    accepted_host = num_accepted_tokens_gpu.detach().cpu()
    accepted = accepted_host[safe_idx].tolist()
    src_cols = state_idx_gpu.detach().cpu()[safe_idx].tolist()
    new_computed = new_num_computed_tokens_gpu.detach().cpu()[safe_idx].tolist()

    resets, copies = _decide(slots, accepted, src_cols, new_computed, self.block_size)

    if resets:
        host = accepted_host.clone()
        index = torch.tensor(resets, dtype=torch.int64)
        if bool((index >= host.shape[0]).any()):
            raise ValueError(
                f"evas mamba postprocess: reset slot outside "
                f"[0, {host.shape[0]})"
            )
        host[index] = 1
        num_accepted_tokens_gpu.copy_(host)
    if not copies:
        return

    for table, entries in plan:
        rows = {slot: table[slot].cpu().tolist() for slot, *_ in copies}
        for slot, src_col, dest_col, bias in copies:
            row = rows[slot]
            dst_id = row[dest_col]
            for state, kind, conv_first, width in entries:
                src_id = row[src_col + bias] if kind == "temporal" else row[src_col]
                if int(src_id) < 0 or int(dst_id) < 0:
                    raise ValueError(
                        f"evas mamba postprocess: negative block id "
                        f"(src={src_id}, dst={dst_id}) for slot {slot}"
                    )
                MP._copy_entry(state, kind, conv_first, width, src_id, dst_id, bias)


def patch_mamba_postprocess_align() -> None:
    """Replace the fused align postprocess with the plan-based copy path."""
    if _PATCHED:
        return
    from vllm.v1.worker.mamba_utils import MambaSpecDecodeGPUContext

    current = MambaSpecDecodeGPUContext.run_fused_postprocess_align
    if is_patched(current, "_evas_plan_aligned"):
        globals()["_PATCHED"] = True
        return
    install_shim(
        globals(),
        bindings=[
            (
                MambaSpecDecodeGPUContext,
                "_evas_original_postprocess_align",
                current,
            ),
            (
                MambaSpecDecodeGPUContext,
                "run_fused_postprocess_align",
                _postprocess_align,
            ),
        ],
        markers=[(_postprocess_align, "_evas_plan_aligned")],
    )
