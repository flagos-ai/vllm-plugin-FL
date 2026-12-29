# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Group valid C550 routes into padded expert blocks without indexing a negative expert (v2 direct CompiledKernel.run)."""

import torch
import triton
import triton.language as tl
from ds_triton_fast import FastTritonKernel


@triton.jit
def _owner(
    IDS, MAP, pos, nr, E: tl.constexpr, MAP_LEN: tl.constexpr, MAPPED: tl.constexpr
):
    expert = tl.load(IDS + pos, mask=pos < nr, other=-1).to(tl.int32)
    if MAPPED:
        valid_key = (expert >= 0) & (expert < MAP_LEN)
        expert = tl.load(MAP + tl.where(valid_key, expert, 0), mask=valid_key, other=-1)
    return expert, (expert >= 0) & (expert < E)


@triton.jit
def dsv4_route_histograms(
    IDS,
    MAP,
    PARTS,
    NR,
    E: tl.constexpr,
    EP: tl.constexpr,
    MAP_LEN: tl.constexpr,
    MAPPED: tl.constexpr,
    TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    pos = tile * TILE + tl.arange(0, TILE)
    expert, valid = _owner(IDS, MAP, pos, NR, E, MAP_LEN, MAPPED)
    counts = tl.histogram(tl.where(valid, expert, 0), EP)
    experts = tl.arange(0, EP)
    counts -= tl.where(experts == 0, tl.sum((~valid).to(tl.int32), 0), 0)
    tl.store(PARTS + tile * E + experts, counts, mask=experts < E)


@triton.jit
def dsv4_align_blocks(
    PARTS,
    SORTED,
    GROUPS,
    TOTAL,
    CURSORS,
    NR,
    CAP,
    NG,
    NPART: tl.constexpr,
    E: tl.constexpr,
    EP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = tl.arange(0, TILE)
    if pid == 0:
        experts = tl.arange(0, EP)
        counts = tl.full((EP,), 0, tl.int32)
        for tile in range(NPART):
            counts += tl.load(PARTS + tile * E + experts, mask=experts < E, other=0)
        blocks = tl.cdiv(counts, BLOCK_M)
        starts = tl.cumsum(blocks, 0) - blocks
        total = tl.sum(blocks, 0)
        tl.store(TOTAL, total * BLOCK_M)
        tl.store(CURSORS + experts, starts * BLOCK_M, mask=experts < E)
        for i in range(tl.cdiv(NG, TILE)):
            groups = i * TILE + offsets
            tl.store(GROUPS + groups, -1, mask=(groups >= total) & (groups < NG))
        for i in range(tl.max(blocks, 0)):
            group = starts + i
            tl.store(GROUPS + group, experts, mask=(i < blocks) & (group < NG))
    else:
        pos = (pid - 1) * TILE + offsets
        tl.store(SORTED + pos, NR, mask=pos < CAP)


@triton.jit
def dsv4_scatter_routes(
    IDS,
    MAP,
    SORTED,
    CURSORS,
    NR,
    CAP,
    E: tl.constexpr,
    MAP_LEN: tl.constexpr,
    MAPPED: tl.constexpr,
    TILE: tl.constexpr,
):
    pos = tl.program_id(0) * TILE + tl.arange(0, TILE)
    expert, valid = _owner(IDS, MAP, pos, NR, E, MAP_LEN, MAPPED)
    slot = tl.atomic_add(
        CURSORS + tl.where(valid, expert, 0), 1, mask=valid, sem="relaxed"
    )
    target = tl.where(valid, slot, 0)
    tl.store(SORTED + target, pos, mask=valid & (target < CAP))


_HIST_L = FastTritonKernel(dsv4_route_histograms, num_warps=4)
_ALIGN_L = FastTritonKernel(dsv4_align_blocks, num_warps=4)
_SCAT_L = FastTritonKernel(dsv4_scatter_routes, num_warps=4)


def align(
    ids, num_experts, block_size, sorted_ids, expert_ids, padded, expert_map=None
):
    if num_experts < 1 or block_size < 1:
        raise ValueError("num_experts and block_size must be positive")
    nr = ids.numel()
    cap = sorted_ids.numel()
    if not nr:
        sorted_ids.fill_(0)
        expert_ids.fill_(-1)
        padded.zero_()
        return
    map_arg = ids if expert_map is None else expert_map.contiguous()
    map_len = 0 if expert_map is None else expert_map.numel()
    mapped = expert_map is not None
    tile = 256
    ntiles = (nr + tile - 1) // tile
    extent = triton.next_power_of_2(num_experts)
    dev = ids.device
    dev_idx = dev.index
    parts = torch.empty((ntiles, num_experts), device=dev, dtype=torch.int32)
    cursors = torch.empty((num_experts,), device=dev, dtype=torch.int32)
    if not ids.is_contiguous():
        ids = ids.contiguous()
    ng = expert_ids.numel()

    ids_al = (ids.data_ptr() & 15) == 0
    map_al = (map_arg.data_ptr() & 15) == 0
    parts_al = (parts.data_ptr() & 15) == 0
    sorted_al = (sorted_ids.data_ptr() & 15) == 0
    groups_al = (expert_ids.data_ptr() & 15) == 0
    pad_al = (padded.data_ptr() & 15) == 0
    cur_al = (cursors.data_ptr() & 15) == 0
    nr_s = (nr == 1, (nr & 15) == 0)
    cap_s = (cap == 1, (cap & 15) == 0)
    ng_s = (ng == 1, (ng & 15) == 0)

    k1 = (
        dev_idx,
        ids.dtype,
        map_arg.dtype,
        ids_al,
        map_al,
        parts_al,
        nr_s,
        num_experts,
        extent,
        map_len,
        mapped,
        tile,
    )
    _HIST_L.launch(
        dev_idx,
        ntiles,
        1,
        1,
        k1,
        ids,
        map_arg,
        parts,
        nr,
        num_experts,
        extent,
        map_len,
        mapped,
        tile,
    )

    k2 = (
        dev_idx,
        sorted_ids.dtype,
        expert_ids.dtype,
        padded.dtype,
        parts_al,
        sorted_al,
        groups_al,
        pad_al,
        cur_al,
        nr_s,
        cap_s,
        ng_s,
        ntiles,
        num_experts,
        extent,
        block_size,
        tile,
    )
    _ALIGN_L.launch(
        dev_idx,
        1 + (cap + tile - 1) // tile,
        1,
        1,
        k2,
        parts,
        sorted_ids,
        expert_ids,
        padded,
        cursors,
        nr,
        cap,
        ng,
        ntiles,
        num_experts,
        extent,
        block_size,
        tile,
    )

    k3 = (
        dev_idx,
        ids.dtype,
        map_arg.dtype,
        sorted_ids.dtype,
        ids_al,
        map_al,
        sorted_al,
        cur_al,
        nr_s,
        cap_s,
        num_experts,
        map_len,
        mapped,
        tile,
    )
    _SCAT_L.launch(
        dev_idx,
        ntiles,
        1,
        1,
        k3,
        ids,
        map_arg,
        sorted_ids,
        cursors,
        nr,
        cap,
        num_experts,
        map_len,
        mapped,
        tile,
    )
