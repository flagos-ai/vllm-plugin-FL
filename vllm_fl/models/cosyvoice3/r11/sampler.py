# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""CosyVoice3 uses vLLM top-k=25, no nucleus filtering. Keep all ties at the threshold."""

import torch
import triton
import triton.language as tl

from .audio import require


@triton.jit
def cv3_topk_threshold(LOGITS, K, N, STRIDE, W: tl.constexpr, RADIX: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, W)
    addr = LOGITS + row * STRIDE + j
    v = tl.load(addr, j < N, other=-float("inf"))
    k = tl.load(K + row).to(tl.int32)
    if RADIX:
        # Float sign-magnitude to monotonically ordered 32-bit keys.
        raw = v.to(tl.int32, bitcast=True)
        key = tl.where(raw < 0, ~raw, raw ^ -2147483648).to(tl.uint32)
        chosen = tl.full((1,), 0, tl.uint32)
        for shift in tl.static_range(24, -1, -8):
            high = (key >> shift).to(tl.uint32)
            prior = chosen << 8
            digit = (high & 255).to(tl.int32)
            index = tl.where((high >> 8) == chosen, digit, 256)
            buckets = tl.histogram(index, 512)
            ix = tl.arange(0, 512)
            bigger = (
                tl.cumsum(tl.where(ix < 256, buckets, 0), 0, reverse=True) - buckets
            )
            winner = tl.max(
                tl.where((ix < 256) & (bigger < k) & (bigger + buckets >= k), ix, 0), 0
            )
            k -= tl.sum(tl.where(ix == winner, bigger, 0), 0)
            chosen = (prior | winner.to(tl.uint32)).to(tl.uint32)
        threshold = tl.max(tl.where(key == chosen, v, -float("inf")), 0)
    else:
        if k <= 32:
            top = tl.topk(v, 32)
            threshold = tl.max(
                tl.where(tl.arange(0, 32) == k - 1, top, -float("inf")), 0
            )
        else:
            top_all = tl.sort(v, descending=True)
            threshold = tl.max(tl.where(j == k - 1, top_all, -float("inf")), 0)
    tl.store(addr, tl.where(v < threshold, -float("inf"), v), j < N)


def filter_logits(logits, k, p, radix=True):
    if k is None and p is None:
        return logits
    require(
        p is None and k is not None,
        "Only the CosyVoice3 top-k-only configuration is supported",
    )
    require(
        logits.is_cuda
        and logits.ndim == 2
        and logits.stride(1) == 1
        and logits.dtype == torch.float32
        and k.device == logits.device
        and k.is_contiguous()
        and k.numel() == len(logits),
        "Invalid CosyVoice3 sampling data",
    )
    if k.is_neg():
        k = k.resolve_neg()
    if logits.is_neg():
        work = logits.resolve_neg()
        filter_logits(work, k, p, radix)
        return logits.copy_(work)
    cv3_topk_threshold[(len(logits),)](
        logits,
        k,
        logits.shape[1],
        logits.stride(0),
        W=max(32, triton.next_power_of_2(logits.shape[1])),
        RADIX=radix,
        num_warps=8,
    )
    return logits
