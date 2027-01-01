# SPDX-License-Identifier: Apache-2.0
"""Warm the active indexer fill before capture, using the local Triton cache."""

import fcntl
import logging
import os
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


@contextmanager
def _tune_lock(tuner):
    root = os.environ.get("TRITON_CACHE_DIR")
    if not root or not getattr(tuner, "cache_results", False):
        yield
        return
    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".hy4-bf16-full-prewarm.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@lru_cache(maxsize=4)
def prewarm(device, max_len, rows):
    import flag_gems

    from vllm_fl.utils import use_flaggems_op

    # Inspect the actual loaded function, including backend replacements.
    # A different provider may expose no tuner or use a different cache key.
    full = getattr(flag_gems, "full", None) if use_flaggems_op("full") else None
    tuner = getattr(full, "__globals__", {}).get("full_kernel_scale")
    limit = min(rows, 64)
    hits = 0
    with torch.cuda.device(device), _tune_lock(tuner):
        for count in range(1, limit + 1):
            # Follow the identical dispatch used by decode_logits.
            torch.full((count, max_len), -torch.inf, device=device, dtype=torch.float32)
            if tuner is not None:
                key = (count * max_len, str(torch.float32))
                best = getattr(tuner, "best_config", None)
                cache = getattr(tuner, "cache", None)
                if (
                    best is not None
                    and isinstance(cache, dict)
                    and cache.get(key) == best
                ):
                    hits += 1
        torch.cuda.synchronize(device)
    if full is not None and hits != limit:
        logger.warning(
            "HY4 MetaX full verified %d/%d tune keys on %s, check the active fill provider",
            hits,
            limit,
            device,
        )
    elif tuner is not None:
        logger.info("HY4 MetaX full verified %d tune keys on %s", hits, device)
