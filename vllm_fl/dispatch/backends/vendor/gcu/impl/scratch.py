# Copyright (c) 2026 BAAI. All rights reserved.

"""Stream-scoped ownership helpers for persistent GCU scratch buffers."""

from __future__ import annotations

import os

import torch


def stream_scope() -> int | None:
    """Return the eager stream id owning a scratch buffer.

    ``None`` is the default stream and the graph-capture/replay scope: capture
    must reuse the buffer allocated before capture instead of allocating one
    inside the capture region.  Non-default eager streams get their own scope
    so concurrent streams cannot overwrite each other's scratch data.
    """
    gcu = getattr(torch, "gcu", None)
    if gcu is None:
        return None
    if gcu.is_current_stream_capturing():
        return None
    stream = gcu.current_stream()
    stream_id = getattr(stream, "stream_id", None)
    return None if not stream_id else int(stream_id)


def scratch_key(tag: str, cache: torch.Tensor) -> tuple:
    """Key a scratch buffer, isolating only small buffers per eager stream.

    Large KV-cache temporaries are shared: duplicating them per stream costs
    hundreds of MiB per layer and OOMs the 35B graph path.  The shared buffer
    is safe because the validated runtime uses one default stream; capture and
    replay are serialized.  The cap is a workspace budget, overridable via
    VLLM_FL_GCU_SCRATCH_PER_STREAM_MAX_MB.
    """
    scope = stream_scope()
    if scope is not None:
        limit_mb = float(
            os.environ.get("VLLM_FL_GCU_SCRATCH_PER_STREAM_MAX_MB", "64")
        )
        limit = int(limit_mb * 1024 * 1024)
        if cache.numel() * cache.element_size() > limit:
            scope = None
    return (
        tag,
        cache.device.index,
        cache.dtype,
        tuple(cache.shape),
        scope,
    )


def lookup_scratch(mapping: dict, tag: str, cache: torch.Tensor) -> tuple[tuple, torch.Tensor | None]:
    """Return (key, buffer) for a scratch allocation.

    During graph capture the current stream is the capture stream, not the
    eager stream that allocated the buffer.  Reuse the first buffer for the
    same base descriptor; capture/replay is serialized, so sharing it with the
    eager owner is safe.
    """
    key = scratch_key(tag, cache)
    target = mapping.get(key)
    if target is None:
        gcu = getattr(torch, "gcu", None)
        if gcu is not None and gcu.is_current_stream_capturing():
            base = key[:-1]
            for existing_key, existing in mapping.items():
                if existing_key[:-1] == base:
                    return key, existing
    return key, target
