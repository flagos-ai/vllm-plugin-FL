# SPDX-License-Identifier: Apache-2.0
"""Prepare HY4's dynamic provider buckets before reserving the KV cache."""

import logging
from functools import lru_cache

import torch

logger = logging.getLogger(__name__)


def concat_rows(limit):
    """One representative per ceil(log2(rows * 8 * 576)) provider key."""
    size = 8 * 576
    rows = 1
    while rows <= limit:
        yield rows
        bound = 1 << (rows * size - 1).bit_length()
        rows = bound // size + 1


@lru_cache(maxsize=4)
def prewarm_routes(device, limit, concat):
    """Final TP8, BF16, eight routed experts; run once per worker."""
    from flaggems_vllm.ops.moe_sum import moe_sum

    buckets = tuple(concat_rows(limit)) if concat is not None else ()
    with torch.cuda.device(device), torch.inference_mode():
        if buckets:
            # Allocate no more than one batch. The provider tunes on output
            # size and width, independently of the three leading strides.
            opts = {"device": device, "dtype": torch.bfloat16}
            latent = torch.zeros((limit, 8, 512), **opts)
            rope = torch.zeros((limit, 8, 64), **opts)
            output = torch.empty((limit, 8, 576), **opts)
            for n in buckets:
                concat(latent[:n], rope[:n], output[:n])
            del latent, rope, output

        # Graph capture covers 1..64. The regular profile covers 2048.
        # The multi-token kernel has a separate tuning key for 128..1023.
        if limit >= 128:
            hidden = torch.zeros((128, 8, 6144), device=device, dtype=torch.bfloat16)
            moe_sum(hidden, hidden.new_empty((128, 6144)))
        torch.cuda.synchronize(device)
    logger.info("HY4 provider warmup: %d MLA buckets, rows=%d", len(buckets), limit)


def linear_rows(limit):
    """Represent every align32 key of the pinned MetaX linear tuner."""
    for rows in (1, 2, 4, 8, 16, 32):
        if limit > rows // 2:
            yield min(rows, limit)
    for rows in range(64, limit + 32, 32):
        yield min(rows, limit)


@lru_cache(maxsize=4)
def prewarm_linear(device, limit, last_stage):
    """Warm only Final's unquantized TP8 projections, before KV sizing."""
    from flag_gems import linear

    # A mixed prefill can stop at any row, even between graph buckets.
    # The tuner otherwise requests its eviction buffer during serving.
    # Visit large weights first. The tuner can retain its last arguments.
    specs = []
    if last_stage:
        specs.append((15104, 6144, torch.float32, 1, 64))
    specs.extend(
        [
            (2048, 6144, torch.bfloat16, 1, limit),
            (4096, 2048, torch.bfloat16, 1, limit),
            (256, 6144, torch.float32, 1, limit),
            (8, 24576, torch.float32, 65, limit),
        ]
    )
    if last_stage:
        specs.append((4, 24576, torch.float32, 1, limit))
    specs.append((160, 6144, torch.bfloat16, 1, limit))
    count = 0
    with torch.cuda.device(device), torch.inference_mode():
        for n, k, dtype, first, last in specs:
            maximum = min(last, limit)
            if maximum < first:
                continue
            weight = torch.zeros((n, k), device=device, dtype=dtype)
            x = torch.zeros((maximum, k), device=device, dtype=dtype)
            for m in reversed(tuple(linear_rows(maximum))):
                if m >= first:
                    linear(x[:m], weight)
                    count += 1
            del x, weight
        torch.cuda.synchronize(device)
    logger.info("HY4 linear warmup: %d keys, last stage=%s", count, last_stage)
