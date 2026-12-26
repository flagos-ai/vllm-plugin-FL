# Copyright (c) 2026 BAAI. All rights reserved.
"""PyTorch replacements for the V2 block-table kernels.

``vllm/v1/worker/gpu/block_table.py`` gathers per-request block tables and
builds slot mappings with Triton kernels that the LPU compiler rejects.  The
index math is request-scale, so it runs on the host and only the resulting
slices are copied to the device.

Restore condition: reinstall the upstream block-table kernels once the EVAS
Triton backend compiles them, and re-run the contract probe.
"""

from __future__ import annotations

import torch

from ._torch_shim import install_shim

_PATCHED = False


def gather_block_tables(
    self,
    idx_mapping: torch.Tensor,
    num_reqs_padded: int,
    out: tuple[torch.Tensor, ...] | None = None,
    out_ptrs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    if self.num_kv_cache_groups == 0:
        return ()
    if out is None:
        out = tuple(self.input_block_tables)
    else:
        assert out_ptrs is not None
        assert len(out) == self.num_kv_cache_groups

    mapping = idx_mapping.cpu().long()
    num_reqs = mapping.numel()
    num_blocks = self.num_blocks.gpu.cpu()

    for group_id in range(self.num_kv_cache_groups):
        dst = out[group_id]
        table = self.block_tables[group_id].gpu
        for batch_idx in range(num_reqs_padded):
            if batch_idx >= num_reqs:
                # Padded rows must not keep a previous step's block ids.
                dst[batch_idx] = 0
                continue
            req = int(mapping[batch_idx])
            if req < 0:
                dst[batch_idx] = 0
                continue
            count = int(num_blocks[group_id, req])
            if count:
                dst[batch_idx, :count] = table[req, :count]
    return tuple(bt[:num_reqs_padded] for bt in out)


def _local_positions(
    positions: torch.Tensor,
    kv_block_size: int,
    cp_size: int,
    cp_rank: int,
    cp_interleave: int,
    sharded: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map global positions onto this context-parallel rank's local ones."""
    if cp_size == 1 or not sharded:
        return positions, torch.ones(positions.shape, dtype=torch.bool)
    virtual_block_size = kv_block_size * cp_size
    virtual_block_indices = torch.div(
        positions, virtual_block_size, rounding_mode="floor"
    )
    virtual_block_offsets = positions - virtual_block_indices * virtual_block_size
    is_local = (
        torch.div(virtual_block_offsets, cp_interleave, rounding_mode="floor") % cp_size
        == cp_rank
    )
    rounds = torch.div(
        virtual_block_offsets, cp_interleave * cp_size, rounding_mode="floor"
    )
    remainder = virtual_block_offsets % cp_interleave
    local_offsets = rounds * cp_interleave + remainder
    local_positions = virtual_block_indices * kv_block_size + local_offsets
    return local_positions, is_local


def compute_slot_mappings(
    self,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    num_tokens_padded: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    from vllm.v1.worker.gpu.block_table import PAD_SLOT_ID

    slot_mappings = self.slot_mappings if out is None else out
    if self.num_kv_cache_groups == 0:
        return slot_mappings[:, :num_tokens_padded]

    mapping = idx_mapping.cpu().long()
    starts = query_start_loc.cpu().long()
    num_reqs = mapping.numel()
    total_tokens = int(starts[num_reqs]) if num_reqs > 0 else 0
    if num_tokens_padded <= 0:
        return slot_mappings[:, :0]

    dcp_sharded = self.dcp_sharded.cpu().tolist()
    pos_cpu = (
        positions[:total_tokens].cpu().long()
        if total_tokens > 0
        else torch.empty((0,), dtype=torch.long)
    )
    max_req = int(mapping.max().item()) if num_reqs > 0 else -1
    dtype = slot_mappings.dtype
    out_len = max(num_tokens_padded, total_tokens)

    for group_id in range(self.num_kv_cache_groups):
        enabled = bool(self._slot_mapping_enabled[group_id])
        if not enabled or total_tokens == 0 or max_req < 0:
            slot_mappings[group_id, :num_tokens_padded].fill_(PAD_SLOT_ID)
            continue

        kv_block_size = int(self.block_sizes[group_id])
        sharded = bool(dcp_sharded[group_id])
        bt_cpu = self.block_tables[group_id].gpu[: max_req + 1].cpu().long()
        max_blocks = int(bt_cpu.shape[1])
        out_cpu = torch.full((out_len,), PAD_SLOT_ID, dtype=dtype, device="cpu")

        for batch_idx in range(num_reqs):
            req = int(mapping[batch_idx])
            start = int(starts[batch_idx])
            end = int(starts[batch_idx + 1])
            if req < 0 or end <= start:
                continue

            pos = pos_cpu[start:end]
            local, is_local = _local_positions(
                pos,
                kv_block_size,
                self.cp_size,
                self.cp_rank,
                self.cp_interleave,
                sharded,
            )
            block_indices = torch.div(local, kv_block_size, rounding_mode="floor")
            if (block_indices < 0).any() or (block_indices >= max_blocks).any():
                raise IndexError(
                    f"compute_slot_mappings: block index out of bounds for "
                    f"group_id={group_id}, req_idx={req}, max_blocks={max_blocks}, "
                    f"kv_block_size={kv_block_size}, pos={pos.tolist()[:16]}, "
                    f"block_indices={block_indices.tolist()[:16]}"
                )
            block_offsets = local - block_indices * kv_block_size
            numbers = bt_cpu[req, block_indices]
            slots = numbers * kv_block_size + block_offsets
            slots = torch.where(is_local, slots, torch.full_like(slots, PAD_SLOT_ID))
            out_cpu[start:end] = slots.to(dtype=dtype)

        slot_mappings[group_id, :num_tokens_padded].copy_(
            out_cpu[:num_tokens_padded], non_blocking=False
        )
    return slot_mappings[:, :num_tokens_padded]


def patch_block_table() -> None:
    """Route the V2 block-table kernels to their PyTorch replacements."""
    if _PATCHED:
        return
    from vllm.v1.worker.gpu.block_table import BlockTables

    replacements = {
        "gather_block_tables": (
            BlockTables.gather_block_tables,
            gather_block_tables,
        ),
        "compute_slot_mappings": (
            BlockTables.compute_slot_mappings,
            compute_slot_mappings,
        ),
    }
    install_shim(
        globals(),
        bindings=[(BlockTables, name, fn) for name, (_, fn) in replacements.items()],
        replacements=replacements,
    )
