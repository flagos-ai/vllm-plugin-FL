# SPDX-License-Identifier: Apache-2.0
# Packed value/index selection adapted from FlagGems-vLLM grouped_topk.py
# Copyright 2026 FlagOS Contributors
"""Single-group routing and EP alignment for 256 experts and eight routes."""

import math

import torch
import triton
import triton.language as tl

MIN_BATCH = 1


@triton.jit
def _sigmoid(value):
    # The actual FlagGems sigmoid used by the frozen HY4 route uses exp2.
    return 1.0 / (1.0 + tl.exp2(-value * 1.4426950408889634))


@triton.jit
def _pack(ranked, expert):
    ranked = tl.where(ranked == 0.0, 0.0, ranked)
    bits = ranked.to(tl.uint32, bitcast=True)
    order = tl.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
    return (order.to(tl.uint64) << 32) | (255 - expert).to(tl.uint64)


@triton.jit
def _unpack_rank(value):
    order = (value >> 32).to(tl.uint32)
    bits = tl.where((order & 0x80000000) != 0, order ^ 0x80000000, ~order)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def hy4_single_group_topk(SCORES, BIAS, VALUES, IDS, stride_row, scale):
    row = tl.program_id(0)
    expert = tl.arange(0, 256)
    slots = tl.arange(0, 8)
    raw = tl.load(SCORES + row * stride_row + expert)
    ranked = _sigmoid(raw) + tl.load(BIAS + expert)
    neg_inf = -float("inf")
    sortable = tl.where(ranked == ranked, ranked, neg_inf)
    winners = tl.topk(_pack(sortable, expert), 8)
    scores = _unpack_rank(winners)
    selected = (255 - (winners & 255)).to(tl.int32)
    group_score = tl.sum(tl.where(slots < 2, scores, 0.0), axis=0)
    group_valid = (group_score > neg_inf) & (group_score < float("inf"))
    if group_valid:
        if tl.min(scores, axis=0) == neg_inf:
            # With fewer than eight rankable experts, the legacy route can
            # select a previous index again after replacing its score by -inf.
            for i in range(8):
                best = tl.max(ranked, axis=0)
                index = tl.min(tl.where(ranked == best, expert, 257), axis=0)
                selected = tl.where(slots == i, index, selected)
                ranked = tl.where(expert == index, neg_inf, ranked)
        chosen = tl.load(
            SCORES + row * stride_row + selected, mask=selected < 256, other=0.0
        )
        weights = tl.where(selected < 256, _sigmoid(chosen), neg_inf)
        weights = weights * (scale / (tl.sum(weights, axis=0) + 1e-20))
    else:
        selected = slots
        weights = tl.full((8,), 0.125, tl.float32)
    tl.store(VALUES + row * 8 + slots, weights)
    tl.store(IDS + row * 8 + slots, selected)


def fused(scores, bias, scale):
    rows = scores.shape[0]
    values = torch.empty((rows, 8), dtype=torch.float32, device=scores.device)
    indices = torch.empty((rows, 8), dtype=torch.int32, device=scores.device)
    with torch.cuda.device(scores.device):
        hy4_single_group_topk[(rows,)](
            scores,
            bias,
            values,
            indices,
            scores.stride(0),
            scale,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return values, indices


def supports(
    scores,
    n_group,
    topk_group,
    topk,
    renormalize,
    routed_scaling_factor,
    bias,
    scoring_func,
):
    return (
        (n_group, topk_group, topk, renormalize, scoring_func) == (1, 1, 8, True, 1)
        and type(routed_scaling_factor) in (int, float)
        and math.isfinite(routed_scaling_factor)
        and scores.is_cuda
        and scores.dtype == torch.float32
        and scores.ndim == 2
        and scores.shape[0] >= MIN_BATCH
        and scores.shape[1] == 256
        and scores.stride(1) == 1
        and scores.stride(0) >= 256
        and bias is not None
        and bias.shape == (256,)
        and bias.dtype == torch.float32
        and bias.device == scores.device
        and bias.is_contiguous()
    )


@triton.jit
def _local_counts(ROUTES, EXPERT_MAP, pos, NR: tl.constexpr, NE: tl.constexpr):
    glob = tl.load(ROUTES + pos, mask=pos < NR, other=NE)
    local = tl.load(EXPERT_MAP + glob, mask=(glob >= 0) & (glob < NE), other=-1)
    valid = (local >= 0) & (local < NE)
    hist = tl.histogram(tl.where(valid, local, 0), NE)
    return hist - tl.where(tl.arange(0, NE) == 0, tl.sum((~valid).to(tl.int32), 0), 0)


@triton.jit
def hy4_ep_count_tiles(
    ROUTES, EXPERT_MAP, PARTS, NR: tl.constexpr, NE: tl.constexpr, CHUNK: tl.constexpr
):
    tile = tl.program_id(0)
    pos = tile * CHUNK + tl.arange(0, CHUNK)
    counts = _local_counts(ROUTES, EXPERT_MAP, pos, NR, NE)
    tl.store(PARTS + tile * NE + tl.arange(0, NE), counts)


@triton.jit
def hy4_ep_align_blocks(
    ROUTES,
    EXPERT_MAP,
    SORTED,
    GROUPS,
    TOTAL,
    CURSORS,
    PARTS,
    NR: tl.constexpr,
    NE: tl.constexpr,
    TILE_M: tl.constexpr,
    CAP: tl.constexpr,
    NG: tl.constexpr,
    CHUNK: tl.constexpr,
    TILED: tl.constexpr,
    NTILES: tl.constexpr,
):
    pid = tl.program_id(0)
    lanes = tl.arange(0, CHUNK)
    if pid == 0:
        experts = tl.arange(0, NE)
        if TILED:
            idx = tl.arange(0, NTILES)[:, None]
            partial = tl.load(
                PARTS + idx * NE + experts[None, :],
                mask=idx < tl.cdiv(NR, CHUNK),
                other=0,
            )
            counts = tl.sum(partial, 0)
        else:
            counts = tl.full((NE,), 0, tl.int32)
            for chunk in range(tl.cdiv(NR, CHUNK)):
                counts += _local_counts(
                    ROUTES, EXPERT_MAP, chunk * CHUNK + lanes, NR, NE
                )
        blocks = tl.cdiv(counts, TILE_M)
        ends = tl.cumsum(blocks, 0)
        starts = ends - blocks
        tl.store(CURSORS + experts, starts * TILE_M)
        total = tl.sum(blocks, 0)
        tl.store(TOTAL, total * TILE_M)
        # Initialize the inactive block tail and fill active expert-owned tiles.
        for j in range(tl.cdiv(NG, CHUNK)):
            ix = j * CHUNK + lanes
            tl.store(GROUPS + ix, -1, mask=(ix >= total) & (ix < NG))
        for j in range(tl.max(blocks, 0)):
            tl.store(GROUPS + starts + j, experts, mask=j < blocks)
    else:
        pos = (pid - 1) * CHUNK + lanes
        tl.store(SORTED + pos, NR, mask=pos < CAP)


@triton.jit
def hy4_ep_sort_local_routes(
    ROUTES,
    EXPERT_MAP,
    SORTED,
    CURSORS,
    NR: tl.constexpr,
    NE: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pos = tl.program_id(0) * CHUNK + tl.arange(0, CHUNK)
    glob = tl.load(ROUTES + pos, mask=pos < NR, other=NE)
    local = tl.load(EXPERT_MAP + glob, mask=(glob >= 0) & (glob < NE), other=-1)
    valid = (pos < NR) & (local >= 0) & (local < NE)
    slot = tl.atomic_add(
        CURSORS + tl.where(valid, local, 0), 1, mask=valid, sem="relaxed"
    )
    tl.store(SORTED + tl.where(valid, slot, 0), pos, mask=valid)


def align(topk_ids, block_size, num_experts, expert_map, pad_sorted_ids=False):
    nr = topk_ids.numel()
    cap = min(nr * block_size, nr + num_experts * (block_size - 1))
    if pad_sorted_ids:
        cap = triton.cdiv(cap, block_size) * block_size
    ng = triton.cdiv(cap, block_size)
    args = dict(dtype=torch.int32, device=topk_ids.device)
    sorted_ids = torch.empty(cap, **args)
    group_ids = torch.empty(ng, **args)
    total = torch.empty(1, **args)
    cursors = torch.empty(num_experts, **args)
    chunk = 256
    tiles = triton.cdiv(nr, chunk)
    tiled = 1024 < nr <= 32768
    partials = torch.empty((tiles, num_experts), **args) if tiled else cursors
    if tiled:
        hy4_ep_count_tiles[(tiles,)](
            topk_ids, expert_map, partials, nr, num_experts, chunk
        )
    hy4_ep_align_blocks[(1 + triton.cdiv(cap, chunk),)](
        topk_ids,
        expert_map,
        sorted_ids,
        group_ids,
        total,
        cursors,
        partials,
        nr,
        num_experts,
        block_size,
        cap,
        ng,
        chunk,
        tiled,
        triton.next_power_of_2(tiles),
        num_warps=4,
    )
    hy4_ep_sort_local_routes[(triton.cdiv(nr, chunk),)](
        topk_ids,
        expert_map,
        sorted_ids,
        cursors,
        nr,
        num_experts,
        chunk,
        num_warps=4,
    )
    return sorted_ids, group_ids, total


def _ep_scratch(hidden, workspace, count):
    # vLLM 0.24 aliases workspace13 with fused_out. Its separate workspace2
    # is scratch for this call and is large enough for both GEMMs in Final.
    if (
        workspace is not None
        and workspace.device == hidden.device
        and workspace.dtype == hidden.dtype
        and workspace.is_contiguous()
        and workspace.numel() >= count
    ):
        return workspace.view(-1)[:count]
    return hidden.new_empty((count,))


def run_ep(
    output,
    hidden,
    w1,
    w2,
    weights,
    ids,
    expert_map,
    config,
    clamp,
    scale_input,
    *,
    fallback_experts=None,
    workspace=None,
):
    """Use the pinned provider's GEMMs without changing its global dispatch."""
    from flaggems_vllm.ops.fused_moe import (
        invoke_fused_moe_triton_kernel,
        try_get_optimal_moe_config,
    )
    from flaggems_vllm.ops.moe_sum import moe_sum

    from .quant import dynamic, fuse

    rows, routes = ids.shape
    local, width, _ = w1.shape
    projected = w2.shape[1]
    scratch = _ep_scratch(hidden, workspace, rows * routes * max(width, projected))
    first = scratch[: rows * routes * width].view(rows, routes, width)
    second = scratch[: rows * routes * projected].view(rows, routes, projected)
    tuning = try_get_optimal_moe_config(
        w1.shape,
        w2.shape,
        routes,
        "int8_w8a8",
        rows,
        local,
        device_index=hidden.device.index,
    )
    if fallback_experts is None:
        order = align(ids, tuning["BLOCK_SIZE_M"], 256, expert_map)
        compute_type = tl.bfloat16
        quantize = dynamic
    else:
        from flaggems_vllm.ops.fused_moe import moe_kernel_quantize_input
        from flaggems_vllm.ops.moe_align_block_size import moe_align_block_size

        count = local if fallback_experts == -1 else fallback_experts
        order = moe_align_block_size(
            ids.contiguous(), tuning["BLOCK_SIZE_M"], count, expert_map
        )
        compute_type = {
            torch.bfloat16: tl.bfloat16,
            torch.float16: tl.float16,
            torch.float32: tl.float32,
        }[hidden.dtype]

        def quantize(x):
            return moe_kernel_quantize_input(x, None, torch.int8, True)

    x, scale = quantize(hidden)
    invoke_fused_moe_triton_kernel(
        x,
        w1,
        first,
        scale,
        config.w1_scale,
        weights,
        *order,
        scale_input,
        routes,
        tuning,
        compute_type,
        use_int8_w8a8=True,
        per_channel_quant=True,
        B_bias=config.w1_bias,
    )

    gate_up = first.view(rows * routes, width)
    if clamp is not None and clamp > 0:
        # Only routed experts carry the checkpoint clamp. A dense SiLU here
        # would silently change scores even if shapes and dtypes matched.
        from .clamp import packed_clamp

        x, scale = quantize(packed_clamp(gate_up, float(clamp)))
    else:
        x, scale = fuse(gate_up)

    # Nonlocal experts were filtered by routing. Their rows must contribute
    # exactly zero, including when a TP rank owns no selected experts.
    second.zero_()
    invoke_fused_moe_triton_kernel(
        x,
        w2,
        second,
        scale,
        config.w2_scale,
        weights,
        *order,
        not scale_input,
        1,
        tuning,
        compute_type,
        use_int8_w8a8=True,
        per_channel_quant=True,
        B_bias=config.w2_bias,
    )
    if output.is_contiguous():
        moe_sum(second, output)
    else:
        result = torch.empty_like(hidden)
        moe_sum(second, result)
        output.copy_(result)
