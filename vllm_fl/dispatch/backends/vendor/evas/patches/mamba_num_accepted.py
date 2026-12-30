# Copyright (c) 2026 BAAI. All rights reserved.
"""Mamba per-request accepted-token scatter for LPU.

``_scatter_num_accepted_kernel`` (``vllm/v1/worker/gpu/model_states/
mamba_hybrid.py``) is launched every sampled step with a **torch.int64**
``idx_mapping`` (``model_runner.py`` builds it with ``dtype=torch.int64``) and
stores ``max(num_sampled, 1)`` into an int32 per-request state vector.  EVAS
does not preserve i64 scalar memory values (the load is narrowed to i32 before
it is used as a pointer offset), so the kernel fails to lower:

    mamba_hybrid.py:412: error: EVAS SDK does not preserve i64 scalar memory
    values; its scalar type conversion narrows them to i32

The scatter touches at most ``num_reqs`` entries of a tiny int32 vector, so it
runs through the host instead -- the same transient-free route the KV block
zeroer uses: read the small state vector once, write the rows on the host,
push it back whole.  No i64 value is narrowed: the indices stay exact Host
Python integers end to end, and only the (int32) accepted counts are stored.

Semantics kept from the kernel: row ``r`` writes
``num_accepted[idx_mapping[r]] = max(num_sampled[r], 1)`` and rows whose index
is negative are skipped.  The producer contract is enforced instead of
assumed: out-of-range indices and duplicate live rows raise (the kernel would
have raced on duplicates; the V2 mapping is one state slot per request row,
and the int64 pointer load never reaches the device).

The sibling ``_fill_num_accepted_kernel`` (int ``num_sampled``) is only
launched by the non-last pipeline-parallel rank (``model_runner.py``
``postprocess_state(input_batch.idx_mapping, 0)``) and is left untouched.

Restore condition: hand the kernel back once EVAS preserves i64 scalar
memory values, and re-run the contract probe.
"""

from __future__ import annotations

import logging

import torch

from ._patch_utils import is_patched, mark_patched, record_binding

logger = logging.getLogger(__name__)

_PATCHED = False

# Call sites this shim must never see: the launch is per sampled step.
_MAX_REQS_GUARD = 1 << 20


class _ScatterShim:
    """Callable with the Triton kernel's ``kernel[grid](...)`` calling shape."""

    def __getitem__(self, grid):
        if isinstance(grid, int):
            grid = (grid,)
        else:
            grid = tuple(grid)

        def launch(idx_mapping, num_sampled, num_accepted):
            _scatter_num_accepted(idx_mapping, num_sampled, num_accepted, grid)

        return launch


def _scatter_num_accepted(idx_mapping, num_sampled, num_accepted, grid=()) -> None:
    if not torch.is_tensor(idx_mapping) or not torch.is_tensor(num_sampled):
        raise TypeError(
            "evas mamba num-accepted shim expects tensors, got "
            f"{type(idx_mapping).__name__}/{type(num_sampled).__name__}"
        )
    if not torch.is_tensor(num_accepted):
        raise TypeError("num_accepted must be a tensor")
    if idx_mapping.dim() != 1 or num_sampled.dim() != 1 or num_accepted.dim() != 1:
        raise ValueError(
            "evas mamba num-accepted shim expects 1-D tensors, got "
            f"{tuple(idx_mapping.shape)}/{tuple(num_sampled.shape)}/"
            f"{tuple(num_accepted.shape)}"
        )
    rows_n = int(idx_mapping.shape[0])
    if grid and rows_n != int(grid[0]):
        raise ValueError(
            f"grid {grid} disagrees with idx_mapping rows {rows_n}"
        )
    if rows_n > _MAX_REQS_GUARD:
        raise ValueError(f"unexpected batch size {rows_n}")
    if int(num_sampled.shape[0]) < rows_n:
        raise ValueError(
            f"num_sampled has {num_sampled.shape[0]} rows for {rows_n} requests"
        )
    if not num_accepted.is_floating_point() and num_accepted.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise TypeError(f"unsupported num_accepted dtype {num_accepted.dtype}")
    if num_accepted.is_floating_point():
        raise TypeError(f"num_accepted must be an integer tensor, got {num_accepted.dtype}")

    max_reqs = int(num_accepted.shape[0])
    idx = idx_mapping[:rows_n].detach().to("cpu")
    if idx_mapping.dtype == torch.bool or idx.dtype.is_floating_point:
        raise TypeError(f"idx_mapping must be an integer tensor, got {idx_mapping.dtype}")
    counts = num_sampled[:rows_n].detach().to("cpu")
    if counts.dtype == torch.bool or counts.dtype.is_floating_point:
        raise TypeError(f"num_sampled must be an integer tensor, got {num_sampled.dtype}")
    counts = counts.to(torch.int64)

    idx_i64 = idx.to(torch.int64)
    if bool(((idx_i64 < -1) | (idx_i64 >= max_reqs)).any()):
        bad = idx_i64[(idx_i64 < -1) | (idx_i64 >= max_reqs)][:8].tolist()
        raise ValueError(
            f"idx_mapping entries outside [-1, {max_reqs}): {bad}"
        )
    keep = idx_i64 >= 0
    live = idx_i64[keep]
    if live.numel() and live.unique().numel() != live.numel():
        ordered = live.sort().values
        dup = ordered[1:][ordered[1:] == ordered[:-1]][:8].tolist()
        raise ValueError(f"duplicate live idx_mapping rows: {dup}")

    values = torch.clamp_min(counts[keep], 1).to(num_accepted.dtype)
    host = num_accepted.detach().to("cpu")
    host[live] = values
    num_accepted.copy_(host)


def patch_mamba_num_accepted() -> None:
    """Swap the sampled-step scatter kernel for the host route (idempotent)."""
    if _PATCHED:
        return
    from vllm.v1.worker.gpu.model_states import mamba_hybrid as MH

    current = getattr(MH, "_scatter_num_accepted_kernel", None)
    if current is None:
        logger.debug("evas: mamba num-accepted kernel not present")
        globals()["_PATCHED"] = True
        return
    if is_patched(current, "_evas_shim"):
        globals()["_PATCHED"] = True
        return
    shim = _ScatterShim()
    mark_patched(shim, "_evas_shim")
    record_binding(MH, "_scatter_num_accepted_kernel")
    MH._scatter_num_accepted_kernel = shim
    globals()["_PATCHED"] = True
