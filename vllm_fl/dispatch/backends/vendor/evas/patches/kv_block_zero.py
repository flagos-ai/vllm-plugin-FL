# Copyright (c) 2026 BAAI. All rights reserved.
"""KV block zeroing for LPU over a shared backing allocation.

The upstream ``_zero_kv_blocks_kernel`` loads int64 scalars (absolute segment
byte addresses, block strides, page sizes and block ids); the EVAS compiler
rejects int64 scalar memory loads.  The replacement keeps the same segment
walk but resolves it to ordinary flat slices: each owned backing storage is
addressed through ``local/packed_cache.storage_flat`` and only the requested
block pages are zeroed on the device with ``zero_()`` -- no host round trip and
no whole-backing H2D.

The block geometry mirrors the upstream segment walk: blocks sit at
``stride(0)`` steps and a block's page spans the dimensions whose stride does
not exceed the block stride, so a layer-compact layout needs no split while
head groups outside the block dimension get one run each.  Adjacent requested
blocks merge into one fill; the gap between blocks (padding past the page) is
never touched.

Ownership: the zeroer only writes backings it collected at construction -- the
attention views and Mamba state segments bound in its ``static_forward_context``.
The zeroer merges runs by storage pointer within that allocation and validates
all backings before the first write. Reuse ordering follows the current stream.

Restore condition: reinstall the upstream zeroer once the EVAS Triton backend
lowers int64 scalar loads, and re-run the contract probe.
"""

from __future__ import annotations

import itertools
import logging

import torch

from ..local.packed_cache import storage_flat
from ._patch_utils import record_binding

logger = logging.getLogger(__name__)

_PATCHED = False


def _view_runs(kv: torch.Tensor):
    """Block runs of one layer view as ``(base, block_stride, page)`` elements.

    ``base`` is the element offset of the run inside the backing storage,
    ``block_stride`` the distance between two blocks, ``page`` the elements a
    block owns.  A run is contiguous, as the upstream kernel assumes.
    """
    block_stride = kv.stride(0)
    outer = [d for d in range(1, kv.ndim) if kv.stride(d) > block_stride]
    inner = [d for d in range(1, kv.ndim) if d not in outer]
    page = 1 + sum((kv.shape[d] - 1) * kv.stride(d) for d in inner)
    if not outer:
        return [(kv.storage_offset(), block_stride, page)]
    runs = []
    for index in itertools.product(*(range(kv.shape[d]) for d in outer)):
        base = kv.storage_offset() + sum(
            i * kv.stride(d) for i, d in zip(index, outer)
        )
        runs.append((base, block_stride, page))
    return runs


def _collect_kv_segments(
    device,
    attn_groups,
    kernel_block_sizes,
    static_forward_context,
    num_blocks,
    runner_only_attn_layers,
):
    """Collect one segment list per backing storage (``flat``, blocks, runs)."""
    from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec

    if num_blocks <= 0:
        raise ValueError(f"KV block zeroing needs a positive block count, got {num_blocks}")

    segments: dict[int, list] = {}
    order: list[int] = []
    state_segments = []
    for group in attn_groups:
        if isinstance(group.kv_cache_spec, MambaSpec):
            for layer_name in group.layer_names:
                if layer_name in runner_only_attn_layers:
                    continue
                states = static_forward_context[layer_name].kv_cache
                if isinstance(states, tuple) and states:
                    state_segments.extend(getattr(states[0], "_evas_state_segments", ()))
            continue
        if not isinstance(group.kv_cache_spec, AttentionSpec):
            continue
        if group.kv_cache_group_id >= len(kernel_block_sizes):
            continue
        for layer_name in group.layer_names:
            if layer_name in runner_only_attn_layers:
                continue
            kv = static_forward_context[layer_name].kv_cache
            if not isinstance(kv, torch.Tensor) or kv.device.type != device.type:
                continue
            if group.kernel_block_stride:
                kv = group.map_kv_cache_to_manager_blocks(kv, num_blocks)
            num_cache_blocks = kv.shape[0]
            if num_cache_blocks == 0 or num_cache_blocks % num_blocks:
                raise ValueError(
                    f"{layer_name}: {num_cache_blocks} kernel blocks is not a "
                    f"multiple of {num_blocks} manager blocks"
                )
            key = kv.untyped_storage().data_ptr()
            if key not in segments:
                segments[key] = [storage_flat(kv), num_blocks, []]
                order.append(key)
            segments[key][2].extend(_view_runs(kv))

    collected = []
    for key in order:
        flat, blocks, runs = segments[key]
        collected.append((flat, blocks, sorted(set(runs))))
    return collected + state_segments


def _block_intervals(runs, ids, numel):
    """Merged zero intervals for the requested ids, validating the geometry first."""
    intervals = []
    for base, stride, page in runs:
        run_start = None
        run_end = 0
        for block_id in ids:
            start = base + block_id * stride
            end = start + page
            if end > numel:
                raise ValueError(
                    f"KV block run ends at {end} beyond the {numel} element backing"
                )
            if run_start is not None and start != run_end:
                intervals.append((run_start, run_end))
                run_start = None
            if run_start is None:
                run_start = start
            run_end = end
        if run_start is not None:
            intervals.append((run_start, run_end))
    return intervals


def _zero_block_ids(self, block_ids) -> None:
    """Zero the given manager blocks in every owned backing storage.

    Zeroing runs on the device over the flat storage view, so only the
    requested pages are written (no host round trip, no whole-backing H2D).
    Every backing is validated before the first write: an out-of-range id or a
    corrupt page span therefore leaves all backings untouched instead of
    zeroing some of them.  Reuse ordering comes from the current stream: the
    scheduler only hands the block out after this call returns on the same
    stream; a caller zeroing on another stream must synchronize first.
    """
    if not block_ids or not self._evas_kv_segments:
        return
    ids = sorted({int(block_id) for block_id in block_ids})
    planned = []
    for flat, num_blocks, runs in self._evas_kv_segments:
        for block_id in ids:
            if block_id < 0 or block_id >= num_blocks:
                raise ValueError(
                    f"KV block id {block_id} is outside [0, {num_blocks}); the "
                    "upstream kernel would write out of bounds"
                )
        planned.append((flat, _block_intervals(runs, ids, flat.numel())))
    # Validation finished: apply, in the same order, exactly the target pages.
    for flat, intervals in planned:
        for start, end in intervals:
            flat[start:end].zero_()


def _init_kv_block_zeroer(
    self,
    device,
    attn_groups_iter,
    kernel_block_sizes,
    static_forward_context,
    num_blocks,
    runner_only_attn_layers=None,
):
    self.device = device
    # Kept for callers that read the upstream metadata attribute.
    self._meta = None
    segments = _collect_kv_segments(
        device,
        attn_groups_iter,
        kernel_block_sizes,
        static_forward_context,
        num_blocks,
        runner_only_attn_layers or set(),
    )
    # Merge by backing storage so a shared hybrid buffer zeros the full
    # manager block stride once, including the Mamba state tail.
    merged: dict[int, list] = {}
    order: list[int] = []
    for flat, blocks, runs in segments:
        key = flat.untyped_storage().data_ptr()
        if key not in merged:
            merged[key] = [flat, blocks, {}]
            order.append(key)
        elif merged[key][1] != blocks:
            # One backing storage cannot belong to two block counts: that
            # means the two ownership sources disagree about the same pool.
            raise ValueError(
                f"KV backing {key:#x} is registered with {merged[key][1]} and "
                f"{blocks} manager blocks"
            )
        run_map = merged[key][2]
        for base, stride, page in runs:
            prev = run_map.get((base, stride), 0)
            if page > prev:
                run_map[(base, stride)] = page
    self._evas_kv_segments = [
        (
            merged[key][0],
            merged[key][1],
            sorted((base, stride, page) for (base, stride), page in merged[key][2].items()),
        )
        for key in order
    ]


def patch_kv_block_zero() -> None:
    """Swap the Triton zeroer for the host round-trip implementation."""
    if _PATCHED:
        return
    from vllm.v1.worker.utils import KVBlockZeroer

    if KVBlockZeroer.zero_block_ids is _zero_block_ids:
        globals()["_PATCHED"] = True
        return
    record_binding(KVBlockZeroer, "__init__")
    KVBlockZeroer.__init__ = _init_kv_block_zeroer
    record_binding(KVBlockZeroer, "zero_block_ids")
    KVBlockZeroer.zero_block_ids = _zero_block_ids
    globals()["_PATCHED"] = True
