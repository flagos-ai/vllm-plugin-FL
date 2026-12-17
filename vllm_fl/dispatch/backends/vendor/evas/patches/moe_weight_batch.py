# Copyright (c) 2026 BAAI. All rights reserved.
"""Batch routed-expert weight loading on the LPU platform.

``RoutedExperts.load_weights`` copies one checkpoint tensor per expert into the
device parameter (``weight_loader`` -> ``expert_data.copy_``). A 256-expert
layer with per-expert checkpoint keys therefore issues thousands of small
host-to-device copies, and the LPU pays a fixed per-copy cost of several
milliseconds: a 35B-A3B FP8 load spends ~3.5 minutes here while the same
bytes moved as large blocks finish in seconds.

This patch keeps every upstream layout rule (TP narrowing, w13 halves, scale
layouts, padding, expert mapping) by replaying the original ``weight_loader``
against a host-side staging tensor, then copies each parameter to the device
once. Nothing else changes: same data, same order, same return values.

The patch steps aside for modules where ``load_weights`` would write
module-level parameters directly or address physical experts (fused shared
experts, redundant/EPLB experts), so those keep the upstream per-expert path.
There is no user-facing switch: the fast path applies whenever it is safe.
"""

from __future__ import annotations

import logging
import time

import torch

from ._patch_utils import record_binding

logger = logging.getLogger(__name__)

_APPLIED = False


class _StagingParam:
    """Parameter stand-in whose ``.data`` lives in host memory.

    ``RoutedExperts.weight_loader`` only reads shape/dtype/device off its
    ``param`` argument and writes through ``.data``, so replaying it with this
    proxy keeps the layout logic intact while the real device tensor stays
    untouched until the final copy.
    """

    def __init__(self, param: torch.nn.Parameter, data: torch.Tensor):
        object.__setattr__(self, "_param", param)
        object.__setattr__(self, "data", data)

    def __getattr__(self, name):
        return getattr(self._param, name)

    @property
    def device(self):
        return self.data.device

    @property
    def dtype(self):
        return self.data.dtype


def _can_batch(moe) -> bool:
    """Whether the module is safe to stage in host memory.

    Fused shared experts run a quantizer that writes module-level parameters
    from inside ``weight_loader``; redundant (EPLB) experts expose physical
    expert ids. Both keep the original per-expert path.
    """

    try:
        expert_map = moe.expert_map_manager
        moe_config = moe.moe_config
        return (
            getattr(expert_map, "num_fused_shared_experts", 0) == 0
            and moe_config.num_experts == moe_config.num_logical_experts
            and getattr(moe, "_fused_shared_expert_quantizer", None) is None
        )
    except AttributeError:
        return False


def _batched_load_weights(moe, weights, original_load_weights):
    items = list(weights)
    # Quant methods may create either vLLM parameter subclasses (weight_loader
    # is a property backed by _weight_loader) or plain nn.Parameter with a
    # weight_loader attribute, so probe the callable, not the storage name.
    params = [
        param
        for _, param in moe.named_parameters(recurse=False)
        if callable(getattr(param, "weight_loader", None))
    ]
    if not params:
        return original_load_weights(moe, iter(items))

    originals = {id(param): param.weight_loader for param in params}
    staging: dict[int, torch.Tensor] = {}
    staging_ms = 0.0
    staging_calls = 0

    def make_recorder(real):
        def record(
            param,
            loaded_weight,
            weight_name,
            shard_id,
            expert_id,
            return_success=False,
        ):
            nonlocal staging_ms, staging_calls
            key = id(real)
            buffer = staging.get(key)
            if buffer is None:
                # The final commit copies the whole parameter back, so slices
                # this batch does not write (experts loaded by another call,
                # padding) must keep their current values instead of being
                # replaced with uninitialized staging bytes.
                buffer = real.data.detach().to("cpu", copy=True)
                staging[key] = buffer
            t0 = time.time()
            out = originals[key](
                _StagingParam(real, buffer),
                loaded_weight,
                weight_name,
                shard_id,
                expert_id,
                return_success=return_success,
            )
            staging_ms += (time.time() - t0) * 1000
            staging_calls += 1
            return out

        return record

    t0 = time.time()
    loaded = None
    for param in params:
        param.weight_loader = make_recorder(param)
    try:
        # The upstream loader is a generator: its body (the per-expert loop)
        # only runs when the returned iterator is consumed. Materialize it so
        # every write goes through the staging recorders before the copies.
        loaded = list(original_load_weights(moe, iter(items)))
        for param in params:
            buffer = staging.get(id(param))
            if buffer is not None:
                param.data.copy_(buffer)
    finally:
        # A staging write or device copy may fail. Retrying the module on the
        # device path would hide a broken loader behind a second, differently
        # shaped run, so the first failure propagates with the original
        # weight loaders restored.
        for param in params:
            param.weight_loader = originals[id(param)]

    logger.debug(
        "moe_weight_batch: %s total=%.0f ms staging=%.0f ms over %d calls, "
        "device copies=%d",
        getattr(moe, "layer_name", type(moe).__name__),
        (time.time() - t0) * 1000,
        staging_ms,
        staging_calls,
        len(staging),
    )
    return loaded


def patch_moe_weight_batch() -> bool:
    """Install the batched routed-expert loader (idempotent)."""
    global _APPLIED
    if _APPLIED:
        return True
    from vllm.platforms import current_platform

    if current_platform.device_type != "lpu":
        return False
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    original = RoutedExperts.load_weights

    def load_weights(self, weights):
        if not _can_batch(self):
            logger.debug(
                "moe_weight_batch: per-expert path kept for %s "
                "(fused shared expert or redundant experts present)",
                getattr(self, "layer_name", type(self).__name__),
            )
            return original(self, weights)
        return _batched_load_weights(self, weights, original)

    load_weights._moe_weight_batch = True  # type: ignore[attr-defined]
    record_binding(RoutedExperts, "load_weights")
    RoutedExperts.load_weights = load_weights
    _APPLIED = True
    return True
