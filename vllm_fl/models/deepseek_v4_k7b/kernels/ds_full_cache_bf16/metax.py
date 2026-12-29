# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import logging
from collections.abc import Callable
from functools import partial
from threading import local
from typing import NamedTuple

import torch
import triton

from .generic import (
    _check_args,
    _full_cache_kernel,
    _large_qnorm_full_cache_kernel,
)

logger = logging.getLogger(__name__)
_state = local()
_tensor_guard = getattr(
    getattr(getattr(torch._C, "_dynamo", None), "guards", None), "TensorGuards", None
)
_get_device = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)
_get_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_knobs = getattr(triton, "knobs", None)
_runtime = getattr(_knobs, "runtime", None)
_compilation = getattr(_knobs, "compilation", None)
_hook_chain = getattr(_knobs, "HookChain", None)
# Older FlagTree builds can run the fused JIT without these launch interfaces.
_cache_supported = (
    _tensor_guard is not None
    and _get_stream is not None
    and _hook_chain is not None
    and hasattr(_compilation, "instrumentation_mode")
    and all(
        hasattr(_runtime, name)
        for name in (
            "debug",
            "add_stages_inspection_hook",
            "launch_enter_hook",
            "launch_exit_hook",
        )
    )
)
try:
    from flagtree import _flagprism
except ImportError:
    _flagprism = None


class _Launch(NamedTuple):
    options: tuple
    matches: Callable
    device: int
    launch: Callable
    compiled: object
    scalars: tuple
    entry: object


def _hook_active(hook):
    return hook is not None and (type(hook) is not _hook_chain or bool(hook.calls))


def _can_reuse(entry):
    jit = entry.jit_function
    return (
        _cache_supported
        and not getattr(jit, "pre_run_hooks", True)
        and not getattr(jit, "debug", True)
        and not _runtime.debug
        and not _compilation.instrumentation_mode
        and not _runtime.add_stages_inspection_hook
        and not _hook_active(_runtime.launch_enter_hook)
        and not _hook_active(_runtime.launch_exit_hook)
        and (_flagprism is None or not getattr(_flagprism, "_components", True))
    )


def fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert(
    q: torch.Tensor,
    kv: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    position_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
    cache_block_size: int,
    apply_q_norm: bool = True,
) -> None:
    """Update Q and paged BF16 cache on the calling thread's current MACA stream."""
    logger.debug(
        "GEMS_METAX FUSED_DEEPSEEK_V4_QNORM_ROPE_KV_ROPE_FULL_CACHE_BF16_INSERT"
    )
    tensors = (q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache)
    options = (float(eps), cache_block_size, bool(apply_q_norm))
    plan = getattr(_state, "plan", None)
    if (
        plan is not None
        and _can_reuse(plan.entry)
        and type(cache_block_size) is int
        and options == plan.options
        and plan.matches(*tensors)
        and _get_device() == plan.device
    ):
        # TensorGuards checks metadata, including strides, but not addresses.
        # Validate the sole MACA pointer specialization on each fresh tensor.
        q_ptr, kv_ptr, cache_ptr = q.data_ptr(), kv.data_ptr(), k_cache.data_ptr()
        slots_ptr, pos_ptr, table_ptr = (
            slot_mapping.data_ptr(),
            position_ids.data_ptr(),
            cos_sin_cache.data_ptr(),
        )
        if (q_ptr | kv_ptr | cache_ptr | slots_ptr | pos_ptr | table_ptr) & 15 == 0:
            # MACA accepts validated device addresses and two null scratch slots.
            plan.launch(
                _get_stream(plan.device),
                plan.compiled.function,
                None,
                None,
                plan.compiled.packed_metadata,
                None,
                None,
                None,
                q_ptr,
                kv_ptr,
                cache_ptr,
                slots_ptr,
                pos_ptr,
                table_ptr,
                *plan.scalars,
            )
            return

    _check_args(*tensors, cache_block_size)
    n, h, _ = q.shape
    inserts = slot_mapping.numel()
    rows = n * h
    # On TP8, use a single shared RoPE row instead of gathering the full
    # coefficient matrix per head. Keep explicit FP32 rounding for each product.
    if options[2] and rows >= 4096 and h != 16:
        # Flat groups avoid padded head tiles and reuse the loaded rotary tail.
        entry = _large_qnorm_full_cache_kernel
        query_tiles = triton.cdiv(rows, 8)
        count, mode, warps = rows, rows >= 2**31 - 8, 8
    else:
        entry = _full_cache_kernel
        query_tiles = n * triton.cdiv(h, 8)
        count, mode, warps = query_tiles, options[2], 4
    grid = (query_tiles + triton.cdiv(inserts, 8), 1, 1)
    if not grid[0]:
        return
    scalars = (
        options[0],
        count,
        inserts,
        *k_cache.stride()[:2],
        h,
        cache_block_size,
        mode,
    )
    with torch.cuda.device(q.device):
        with entry.lock:
            compiled = entry.jit_function[grid](*tensors, *scalars, num_warps=warps)
        if not _can_reuse(entry) or not all(type(t) is torch.Tensor for t in tensors):
            return
        # The plain MACA 3.6 launcher needs no scratch buffers, hidden debug
        # argument or launch metadata. Keep every other ABI on its JIT path.
        launcher = compiled.run
        if not (
            type(launcher).__module__ == "triton.backends.metax.driver"
            and type(launcher).__name__ == "MacaLauncher"
            and triton.__version__ == "3.6.0"
            and getattr(launcher, "_debug_enabled", None) is False
            and getattr(launcher, "num_ctas", None) == 1
            and getattr(launcher, "global_scratch_size", None) == 0
            and getattr(launcher, "profile_scratch_size", None) == 0
        ):
            return
        # Accept only MACA's 16-byte pointer specialization. Other codegen
        # assumptions must be checked by the JIT on the next invocation.
        pointer_attrs = getattr(getattr(compiled, "src", None), "attrs", None)
        if not isinstance(pointer_attrs, dict):
            return
        if any(
            not isinstance(index, tuple)
            or len(index) != 1
            or index[0] < 6
            and any(tuple(attr) != ("tt.divisibility", 16) for attr in attrs)
            for index, attrs in pointer_attrs.items()
        ) or not all(t.data_ptr() % 16 == 0 for t in tensors):
            return
        try:
            guard = _tensor_guard(
                *tensors,
                dynamic_dims_sizes=[list(t.shape) for t in tensors],
                dynamic_dims_strides=[list(t.stride()) for t in tensors],
            )
        except (TypeError, RuntimeError):
            return
        _state.plan = _Launch(
            options,
            guard.check,
            q.get_device(),
            partial(launcher.launch, *grid),
            compiled,
            scalars,
            entry,
        )
