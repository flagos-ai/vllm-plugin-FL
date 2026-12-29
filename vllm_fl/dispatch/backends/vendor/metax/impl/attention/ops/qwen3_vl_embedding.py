# SPDX-License-Identifier: Apache-2.0
"""Write one Qwen3-VL text token head into a checked BF16 packed KV page."""

import torch
import triton
import triton.language as tl


@triton.jit
def _store_pair(
    k,
    v,
    cache,
    slots,
    k_row: tl.constexpr,
    v_row: tl.constexpr,
    page_stride: tl.constexpr,
    pages,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slots + token).to(tl.int64)
    if (slot >= 0) & (slot // 16 < pages):
        # K and V are contiguous within each input row, but alternate
        # every 128 elements in the destination. Keep page offsets in int64.
        lane = tl.arange(0, 128)
        start = (slot // 16) * page_stride + (slot % 16) * 2048
        dst = start + head * 256 + lane
        col = head * 128 + lane
        key = tl.load(k + token * k_row + col)
        value = tl.load(v + token * v_row + col)
        tl.store(cache + dst, key)
        tl.store(cache + dst + 128, value)


def write_packed(key, value, key_cache, slots):
    # Only the slot vector is unpadded during piecewise graph replay.
    if not slots.numel():
        return
    # Preserve E1's (tokens, heads) grid with four warps per 128-lane head.
    with torch.cuda.device(key.device):
        _store_pair[(slots.numel(), key.shape[1])](
            key,
            value,
            key_cache,
            slots,
            key.stride(0),
            value.stride(0),
            key_cache.stride(0),
            key_cache.shape[0],
            num_warps=4,
        )
