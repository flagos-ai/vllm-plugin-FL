# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exact radix-select top_k_per_row_prefill for sparse attention.

A single 12-bit histogram pass with a bounded candidate buffer can drop true
TopK entries when too many keys share the threshold bucket. Sparse attention
only requires the exact TopK set, not score order. This kernel refines the Kth
key through 12+10+10 radix bits and emits the exact set in deterministic
source-index order, without candidate truncation or sorting.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _hist_kernel(
    LOGITS,
    STARTS,
    ENDS,
    HIST,
    N,
    stride_lm,
    stride_ln,
    stride_hm,
    BLOCK: tl.constexpr,
    SHIFT: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)

    start = tl.load(STARTS + pid_m).to(tl.int32)
    end = tl.load(ENDS + pid_m).to(tl.int32)

    base = pid_n.to(tl.int32) * BLOCK
    offs = base + tl.arange(0, BLOCK).to(tl.int32)
    in_range = (offs >= start) & (offs < end) & (offs < N)

    v = tl.load(
        LOGITS + pid_m * stride_lm + offs.to(tl.int64) * stride_ln,
        mask=in_range,
        other=float("-inf"),
    )

    bits_u = v.to(tl.uint32, bitcast=True)
    sign_bit = bits_u >> 31
    xor_mask = tl.where(
        sign_bit != 0,
        tl.full([BLOCK], 0xFFFFFFFF, tl.uint32),
        tl.full([BLOCK], 0x80000000, tl.uint32),
    )
    key_u = bits_u ^ xor_mask
    bucket = (key_u >> SHIFT).to(tl.int64)

    tl.atomic_add(HIST + pid_m * stride_hm + bucket, 1, mask=in_range)


@triton.jit
def _initial_threshold_kernel(
    HIST, PREFIX, GT_COUNT, K, stride_hm, BUCKETS: tl.constexpr
):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BUCKETS).to(tl.int64)
    h = tl.load(HIST + pid * stride_hm + offs)

    cs = tl.cumsum(h, axis=0)
    total = tl.sum(h)
    cum_top = total - cs + h
    pass_mask = (cum_top >= K).to(tl.int32)
    n_pass = tl.sum(pass_mask)
    threshold = tl.maximum(n_pass - 1, 0)
    count_greater = tl.sum(tl.where(offs > threshold, h, 0))

    tl.store(PREFIX + pid, threshold)
    tl.store(GT_COUNT + pid, count_greater)


@triton.jit
def _refine_hist_kernel(
    LOGITS,
    STARTS,
    ENDS,
    PREFIX,
    HIST,
    N,
    stride_lm,
    stride_ln,
    stride_hm,
    BLOCK: tl.constexpr,
    PREFIX_SHIFT: tl.constexpr,
    SHIFT: tl.constexpr,
    BUCKET_MASK: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)

    start = tl.load(STARTS + pid_m).to(tl.int32)
    end = tl.load(ENDS + pid_m).to(tl.int32)
    prefix = tl.load(PREFIX + pid_m).to(tl.uint32)
    base = pid_n.to(tl.int32) * BLOCK
    offs = base + tl.arange(0, BLOCK).to(tl.int32)
    in_range = (offs >= start) & (offs < end) & (offs < N)

    value = tl.load(
        LOGITS + pid_m * stride_lm + offs.to(tl.int64) * stride_ln,
        mask=in_range,
        other=float("-inf"),
    )
    bits_u = value.to(tl.uint32, bitcast=True)
    sign_bit = bits_u >> 31
    xor_mask = tl.where(
        sign_bit != 0,
        tl.full([BLOCK], 0xFFFFFFFF, tl.uint32),
        tl.full([BLOCK], 0x80000000, tl.uint32),
    )
    key_u = bits_u ^ xor_mask
    prefix_match = (key_u >> PREFIX_SHIFT) == prefix
    bucket = ((key_u >> SHIFT) & BUCKET_MASK).to(tl.int64)
    tl.atomic_add(
        HIST + pid_m * stride_hm + bucket,
        1,
        mask=in_range & prefix_match,
    )


@triton.jit
def _refine_threshold_kernel(
    HIST,
    PREFIX,
    GT_COUNT,
    K,
    stride_hm,
    BUCKETS: tl.constexpr,
    RADIX_BITS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BUCKETS).to(tl.int64)
    h = tl.load(HIST + pid * stride_hm + offs)
    count_greater_before = tl.load(GT_COUNT + pid)
    rank_in_prefix = K - count_greater_before

    cs = tl.cumsum(h, axis=0)
    total = tl.sum(h)
    cum_top = total - cs + h
    pass_mask = (cum_top >= rank_in_prefix).to(tl.int32)
    n_pass = tl.sum(pass_mask)
    threshold = tl.maximum(n_pass - 1, 0)
    count_greater_here = tl.sum(tl.where(offs > threshold, h, 0))
    old_prefix = tl.load(PREFIX + pid)

    tl.store(PREFIX + pid, (old_prefix << RADIX_BITS) | threshold)
    tl.store(GT_COUNT + pid, count_greater_before + count_greater_here)


@triton.jit
def _count_selected_blocks_kernel(
    LOGITS,
    STARTS,
    ENDS,
    KTH_KEY,
    BLOCK_COUNTS,
    N,
    stride_lm,
    stride_ln,
    stride_bcm,
    stride_bcb,
    BLOCK: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs = pid_n.to(tl.int32) * BLOCK + tl.arange(0, BLOCK).to(tl.int32)
    start = tl.load(STARTS + pid_m).to(tl.int32)
    end = tl.load(ENDS + pid_m).to(tl.int32)
    in_range = (offs >= start) & (offs < end) & (offs < N)

    value = tl.load(
        LOGITS + pid_m * stride_lm + offs.to(tl.int64) * stride_ln,
        mask=in_range,
        other=float("-inf"),
    )
    bits_u = value.to(tl.uint32, bitcast=True)
    sign_bit = bits_u >> 31
    xor_mask = tl.where(
        sign_bit != 0,
        tl.full([BLOCK], 0xFFFFFFFF, tl.uint32),
        tl.full([BLOCK], 0x80000000, tl.uint32),
    )
    key_u = bits_u ^ xor_mask
    kth_key = tl.load(KTH_KEY + pid_m).to(tl.uint32)
    greater = in_range & (key_u > kth_key)
    equal = in_range & (key_u == kth_key)
    counts_base = BLOCK_COUNTS + pid_m * stride_bcm + pid_n * stride_bcb
    tl.store(counts_base, tl.sum(greater.to(tl.int32)))
    tl.store(counts_base + 1, tl.sum(equal.to(tl.int32)))


@triton.jit
def _scan_selected_blocks_kernel(
    BLOCK_COUNTS,
    BLOCK_OFFSETS,
    EQ_TOTAL,
    N_BLOCKS,
    stride_bcm,
    stride_bcb,
    stride_bom,
    stride_bob,
    BLOCKS_PAD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    blocks = tl.arange(0, BLOCKS_PAD).to(tl.int64)
    mask = blocks < N_BLOCKS
    counts_base = BLOCK_COUNTS + pid * stride_bcm + blocks * stride_bcb
    greater_count = tl.load(counts_base, mask=mask, other=0)
    equal_count = tl.load(counts_base + 1, mask=mask, other=0)
    greater_offset = tl.cumsum(greater_count, axis=0) - greater_count
    equal_offset = tl.cumsum(equal_count, axis=0) - equal_count
    offsets_base = BLOCK_OFFSETS + pid * stride_bom + blocks * stride_bob
    tl.store(offsets_base, greater_offset, mask=mask)
    tl.store(offsets_base + 1, equal_offset, mask=mask)
    tl.store(EQ_TOTAL + pid, tl.sum(equal_count))


@triton.jit
def _emit_exact_set_blocks_kernel(
    LOGITS,
    STARTS,
    ENDS,
    KTH_KEY,
    GT_COUNT,
    EQ_TOTAL,
    BLOCK_OFFSETS,
    OUT,
    N,
    K_OUT,
    stride_lm,
    stride_ln,
    stride_bom,
    stride_bob,
    stride_om,
    BLOCK: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    offs = pid_n.to(tl.int32) * BLOCK + tl.arange(0, BLOCK).to(tl.int32)
    start = tl.load(STARTS + pid_m).to(tl.int32)
    end = tl.load(ENDS + pid_m).to(tl.int32)
    in_range = (offs >= start) & (offs < end) & (offs < N)
    value = tl.load(
        LOGITS + pid_m * stride_lm + offs.to(tl.int64) * stride_ln,
        mask=in_range,
        other=float("-inf"),
    )
    bits_u = value.to(tl.uint32, bitcast=True)
    sign_bit = bits_u >> 31
    xor_mask = tl.where(
        sign_bit != 0,
        tl.full([BLOCK], 0xFFFFFFFF, tl.uint32),
        tl.full([BLOCK], 0x80000000, tl.uint32),
    )
    key_u = bits_u ^ xor_mask
    kth_key = tl.load(KTH_KEY + pid_m).to(tl.uint32)
    greater = in_range & (key_u > kth_key)
    equal = in_range & (key_u == kth_key)
    greater_pos = tl.cumsum(greater.to(tl.int32), axis=0) - 1
    equal_pos = tl.cumsum(equal.to(tl.int32), axis=0) - 1
    offsets_base = BLOCK_OFFSETS + pid_m * stride_bom + pid_n * stride_bob
    greater_pos += tl.load(offsets_base)
    equal_pos += tl.load(offsets_base + 1)
    count_greater = tl.load(GT_COUNT + pid_m)
    equal_total = tl.load(EQ_TOTAL + pid_m)
    equal_needed = tl.maximum(K_OUT - count_greater, 0)
    equal_start = tl.maximum(equal_total - equal_needed, 0)
    selected_equal = equal & (equal_pos >= equal_start)
    output_pos = tl.where(
        greater,
        greater_pos,
        count_greater + equal_pos - equal_start,
    )

    selected = (greater | selected_equal) & (output_pos < K_OUT)
    relative_index = offs - start
    tl.store(
        OUT + pid_m * stride_om + output_pos,
        relative_index,
        mask=selected,
    )


def top_k_per_row_prefill(
    logits, row_starts, row_ends, indices, num_rows, stride0, stride1, top_k
):
    """Return the exact TopK index set without imposing score order.

    Three radix passes identify the full uint32 key of the Kth value. The final
    kernel emits every key above it followed by the highest relative indices
    among equal keys, matching the production packed-key tie break.

    Args:
        logits: [num_rows, vocab_size] float32 tensor.
        row_starts: [num_rows] int32 — start of valid range per row (inclusive).
        row_ends: [num_rows] int32 — end of valid range per row (exclusive).
        indices: [num_rows, top_k] int32 — output buffer, filled with 0-based
                 indices relative to row_starts[i]. Caller pre-allocates this.
        num_rows: number of rows.
        stride0: logits.stride(0).
        stride1: logits.stride(1).
        top_k: number of top elements to select per row.
    """
    M = num_rows
    N = logits.shape[1]

    INITIAL_BITS = 12
    INITIAL_BUCKETS = 1 << INITIAL_BITS
    INITIAL_SHIFT = 32 - INITIAL_BITS
    REFINE_BITS = 10
    REFINE_BUCKETS = 1 << REFINE_BITS
    REFINE_MASK = REFINE_BUCKETS - 1

    production_decode = M in (14, 25)
    BLOCK_N = 1024 if production_decode else 2048
    n_blocks = (N + BLOCK_N - 1) // BLOCK_N
    if M >= 512:
        scan_warps, scan_stages = 4, 1
    elif M == 14:
        scan_warps, scan_stages = 8, 1
    elif M == 25:
        scan_warps, scan_stages = 4, 2
    else:
        scan_warps, scan_stages = 8, 2
    refine_warps = 1 if production_decode else 8

    dev = logits.device
    hist_initial = torch.zeros((M, INITIAL_BUCKETS), dtype=torch.int32, device=dev)
    hist_middle = torch.zeros((M, REFINE_BUCKETS), dtype=torch.int32, device=dev)
    hist_low = torch.zeros((M, REFINE_BUCKETS), dtype=torch.int32, device=dev)
    prefix = torch.empty((M,), dtype=torch.int64, device=dev)
    count_greater = torch.empty((M,), dtype=torch.int32, device=dev)

    _hist_kernel[(M, n_blocks)](
        logits,
        row_starts,
        row_ends,
        hist_initial,
        N,
        logits.stride(0),
        logits.stride(1),
        hist_initial.stride(0),
        BLOCK=BLOCK_N,
        SHIFT=INITIAL_SHIFT,
        num_warps=scan_warps,
        num_stages=scan_stages,
    )

    _initial_threshold_kernel[(M,)](
        hist_initial,
        prefix,
        count_greater,
        top_k,
        hist_initial.stride(0),
        BUCKETS=INITIAL_BUCKETS,
        num_warps=8,
    )

    _refine_hist_kernel[(M, n_blocks)](
        logits,
        row_starts,
        row_ends,
        prefix,
        hist_middle,
        N,
        logits.stride(0),
        logits.stride(1),
        hist_middle.stride(0),
        BLOCK=BLOCK_N,
        PREFIX_SHIFT=20,
        SHIFT=10,
        BUCKET_MASK=REFINE_MASK,
        num_warps=scan_warps,
        num_stages=scan_stages,
    )
    _refine_threshold_kernel[(M,)](
        hist_middle,
        prefix,
        count_greater,
        top_k,
        hist_middle.stride(0),
        BUCKETS=REFINE_BUCKETS,
        RADIX_BITS=REFINE_BITS,
        num_warps=refine_warps,
    )

    _refine_hist_kernel[(M, n_blocks)](
        logits,
        row_starts,
        row_ends,
        prefix,
        hist_low,
        N,
        logits.stride(0),
        logits.stride(1),
        hist_low.stride(0),
        BLOCK=BLOCK_N,
        PREFIX_SHIFT=10,
        SHIFT=0,
        BUCKET_MASK=REFINE_MASK,
        num_warps=scan_warps,
        num_stages=scan_stages,
    )
    _refine_threshold_kernel[(M,)](
        hist_low,
        prefix,
        count_greater,
        top_k,
        hist_low.stride(0),
        BUCKETS=REFINE_BUCKETS,
        RADIX_BITS=REFINE_BITS,
        num_warps=refine_warps,
    )

    block_counts = torch.empty((M, n_blocks, 2), dtype=torch.int32, device=dev)
    block_offsets = torch.empty_like(block_counts)
    equal_total = torch.empty((M,), dtype=torch.int32, device=dev)
    _count_selected_blocks_kernel[(M, n_blocks)](
        logits,
        row_starts,
        row_ends,
        prefix,
        block_counts,
        N,
        logits.stride(0),
        logits.stride(1),
        block_counts.stride(0),
        block_counts.stride(1),
        BLOCK=BLOCK_N,
        num_warps=scan_warps,
        num_stages=scan_stages,
    )
    _scan_selected_blocks_kernel[(M,)](
        block_counts,
        block_offsets,
        equal_total,
        n_blocks,
        block_counts.stride(0),
        block_counts.stride(1),
        block_offsets.stride(0),
        block_offsets.stride(1),
        BLOCKS_PAD=triton.next_power_of_2(n_blocks),
        num_warps=1,
        num_stages=1,
    )

    # This must be a separate operation. Contiguous initialization and aliased
    # scatter stores in one Triton program have no inter-lane ordering contract.
    indices.fill_(-1)
    _emit_exact_set_blocks_kernel[(M, n_blocks)](
        logits,
        row_starts,
        row_ends,
        prefix,
        count_greater,
        equal_total,
        block_offsets,
        indices,
        N,
        top_k,
        logits.stride(0),
        logits.stride(1),
        block_offsets.stride(0),
        block_offsets.stride(1),
        indices.stride(0),
        BLOCK=BLOCK_N,
        num_warps=scan_warps,
        num_stages=scan_stages,
    )
