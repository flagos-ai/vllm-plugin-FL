# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Select the two measured TP8 cache shapes and delegate the rest to G."""

import torch

from .fast import _cache16_group
from .metax import fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert as _g

_CONFIG = {1024: (4, 4, False, 2), 16: (2, 2, False, 1)}


def _match(
    q,
    kv,
    k_cache,
    slot_mapping,
    position_ids,
    cos_sin_cache,
    eps,
    cache_block_size,
    apply_q_norm,
):
    if (
        apply_q_norm is not True
        or cache_block_size != 64
        or eps != 1e-6
        or not q.is_cuda
        or q.ndim != 3
    ):
        return None
    n = q.shape[0]
    config = _CONFIG.get(n)
    if (
        config is None
        or q.shape[1:] != (16, 512)
        or kv.shape != (n, 512)
        or slot_mapping.shape != (n,)
        or position_ids.shape != (n,)
        or cos_sin_cache.shape != (1048576, 64)
        or k_cache.ndim != 3
        or not k_cache.shape[0]
        or k_cache.shape[1:] != (64, 512)
    ):
        return None
    if not (
        q.dtype == kv.dtype == k_cache.dtype == torch.bfloat16
        and slot_mapping.dtype == position_ids.dtype == torch.int64
        and cos_sin_cache.dtype == torch.float32
    ):
        return None
    # K2's 64 BF16 rows are part of a larger physical page.
    if k_cache.device != q.device or k_cache.stride() not in (
        (32768, 512, 1),
        (267136, 512, 1),
    ):
        return None
    tensors = (q, kv, slot_mapping, position_ids, cos_sin_cache)
    if not all(t.device == q.device and t.is_contiguous() for t in tensors):
        return None
    return config


_current = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)


def _launch(config, q, kv, cache, slots, positions, table, eps):
    # Called exclusively after _match. Preserve the exact fast.py kernel,
    # including its in-kernel bounds checks on every eager call and replay.
    h, k, pack, warps = config
    n = q.shape[0]
    qtiles = n * (16 // h)
    _cache16_group[(qtiles + n // k,)](
        q,
        kv,
        cache,
        slots,
        positions,
        table,
        qtiles,
        cache.shape[0] * 64,
        table.shape[0],
        eps,
        PAGE_STRIDE=cache.stride(0),
        H=h,
        K=k,
        PACK=pack,
        num_warps=warps,
    )


def fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert(
    q,
    kv,
    k_cache,
    slot_mapping,
    position_ids,
    cos_sin_cache,
    eps,
    cache_block_size,
    apply_q_norm=True,
):
    config = _match(
        q,
        kv,
        k_cache,
        slot_mapping,
        position_ids,
        cos_sin_cache,
        eps,
        cache_block_size,
        apply_q_norm,
    )
    if config is None:
        return _g(
            q,
            kv,
            k_cache,
            slot_mapping,
            position_ids,
            cos_sin_cache,
            eps,
            cache_block_size,
            apply_q_norm,
        )
    device = q.get_device()
    if _current() == device:
        return _launch(
            config, q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache, eps
        )
    with torch.cuda.device(device):
        return _launch(
            config, q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache, eps
        )
