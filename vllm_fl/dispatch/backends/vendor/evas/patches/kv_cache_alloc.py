# Copyright (c) 2026 BAAI. All rights reserved.
"""Allocate the KV cache per layer, in the cache dtype, on one die.

vLLM keeps one int8 pool per KV tensor and hands every layer a strided view of
it.  LPU cannot plan shards from an int8 base, and staging a pool shared by
every layer for an in-place-hostile op duplicates the whole KV footprint, so
this patch allocates one double-die buffer per layer in the cache dtype and
rebuilds the same byte geometry with element-strided ``as_strided`` views.

Hybrid models (Attention + Mamba/GDN) split the tensors: the attention tensors
go through the same per-layer planner, while Mamba tensors get one dense
double-die state array per (slot, state) -- the T-11-proven workaround, tight
block stride and no int8 pool -- installed through ``MambaBase.bind_kv_cache``.
Mixing the two in one allocator is what lets the 27B hybrid cache take this
path at all; before, a single raw-storage tensor forced the whole allocation
back to the int8 pool.

Layouts outside the layer-compact envelope -- padded pages, mixed dtypes, raw
storage specs, overlays, block-outermost -- fall back to the upstream
allocator, and so does any Mamba geometry the dense state arrays cannot
express (``align`` cache mode, speculative/checkpoint blocks, disagreeing
groups).  No single-die allocation: production stays double-die.
"""

from __future__ import annotations

import functools
import logging
from math import prod

import torch

from ..local.double_die import is_double_die_enabled
from ._patch_utils import is_patched, mark_patched, rebind, record_binding

logger = logging.getLogger(__name__)

# Set by ``patch_kv_cache_alloc``; the fallback path.
_ORIGINAL = None


class _Unsupported(Exception):
    """The dtype-native geometry cannot express the upstream byte geometry."""


def _layer_spec(kv_cache_config, tensor):
    """Return ``(group_id, spec)`` for the group owning ``tensor``."""
    from vllm_fl.kv_cache import layer_cache_spec

    layer_name = tensor.layers[0]
    group_id, group = next(
        (group_id, group)
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
        if layer_name in group.layer_names
    )
    return group_id, layer_cache_spec(group, layer_name)


def _extent(shape, strides):
    """Elements spanned by a view, i.e. the buffer it needs from offset 0."""
    return sum((n - 1) * s for n, s in zip(shape, strides)) + 1


def _plan(kv_cache_config, layout, kernel_block_sizes):
    """Resolve one element-strided view per layer, or raise ``_Unsupported``.

    Returns ``(dtype, views)`` with ``views`` holding
    ``(layer_name, shape, strides, extent)`` in elements.  Each layer is
    viewed from the base of its own buffer, so ``tensor.offset`` is not part
    of the returned geometry.
    """
    from vllm.utils.torch_utils import get_dtype_size
    from vllm.v1.kv_cache_interface import (
        compute_layer_kv_cache_shape_bytes,
        compute_layout_strides,
    )

    if not layout.is_layer_compact:
        # A block-outermost layout interleaves every layer inside each block,
        # so a layer has no self-contained region to allocate.
        raise _Unsupported(f"{layout.name} is not layer compact")

    from vllm.v1.kv_cache_interface import MambaSpec

    dtype = None
    views = []
    spans = []
    for tensor in kv_cache_config.kv_cache_tensors:
        group_id, spec = _layer_spec(kv_cache_config, tensor)
        if isinstance(spec, MambaSpec):
            # Mamba state is planned as dense arrays by ``_plan_states``;
            # skip it here so a hybrid config can still use the per-layer
            # attention path.
            continue
        if not spec.has_layer_views:
            # Raw-storage specs keep the backing tensor and lay it out
            # themselves; they cannot be expressed per layer.
            raise _Unsupported(f"{type(spec).__name__} addresses raw storage")
        spec_dtype = getattr(spec, "dtype", None)
        if spec_dtype is None:
            raise _Unsupported("KV cache spec has no dtype")
        if dtype is None:
            dtype = spec_dtype
        elif dtype != spec_dtype:
            raise _Unsupported(f"mixed cache dtypes {dtype} / {spec_dtype}")

        num_blocks = kv_cache_config.num_blocks_of(tensor)
        kernel_block_size = None
        if kernel_block_sizes is not None and group_id < len(kernel_block_sizes):
            kernel_block_size = kernel_block_sizes[group_id]

        num_layers = len(tensor.layers)
        shape_bytes = compute_layer_kv_cache_shape_bytes(
            spec, num_blocks, kernel_block_size
        )
        ratio = shape_bytes[0] // num_blocks
        block_stride = tensor.block_stride
        if ratio > 1:
            # Same rejection as upstream: a padded or layer-interleaved page
            # cannot be split into equal kernel blocks.
            dense_page_size = prod(
                compute_layer_kv_cache_shape_bytes(spec, 1)[1:]
            )
            if block_stride != dense_page_size:
                raise ValueError(
                    f"The resolved KV cache layout ({layout.name}) does not "
                    "store blocks as dense, unpadded pages (block stride "
                    f"{block_stride} != page {dense_page_size}), so a manager "
                    f"block cannot be split into {ratio} kernel blocks of "
                    f"{kernel_block_size} tokens. Reduce --block-size to "
                    f"{kernel_block_size} or set VLLM_KV_CACHE_LAYOUT to a "
                    "layer-compact layout (e.g. LBNHC)."
                )
            block_stride //= ratio

        strides = compute_layout_strides(
            spec,
            num_blocks,
            num_layers,
            layout,
            kernel_block_size,
            fixed_strides=(tensor.layer_stride, block_stride, None, None, None),
        )

        itemsize = get_dtype_size(spec_dtype)
        if shape_bytes[-1] % itemsize or tensor.offset % itemsize:
            raise _Unsupported("content size or offset is not element aligned")
        # ``compute_layout_strides`` returns byte strides in [L, B, H, N, C]
        # order.  Every layout puts the content dim innermost, so its stride is
        # one byte and becomes one element; the rest shrink by the item size,
        # exactly as ``.view(dtype)`` would do them.
        assert strides[4] == 1, f"content dim is not innermost: {strides}"
        if any(stride % itemsize for stride in strides[:4]):
            raise _Unsupported("a byte stride is not element aligned")

        shape = (*shape_bytes[:-1], shape_bytes[-1] // itemsize)
        layer_strides = (*(s // itemsize for s in strides[1:4]), 1)
        extent = _extent(shape, layer_strides)
        mgr_block_stride_bytes = int(tensor.block_stride)
        views.extend(
            (name, shape, layer_strides, extent, mgr_block_stride_bytes)
            for name in tensor.layers
        )
        spans.append((tensor.offset, tensor.offset + tensor.size))

    if not views:
        raise _Unsupported("no layer-view tensors to plan")

    # Overlaid tensors deliberately alias one another's bytes (hybrid groups,
    # packed layouts).  A dedicated buffer per layer would silently break that
    # aliasing, so leave those configurations to the upstream allocator.
    spans.sort()
    if any(start < previous_end for (_, previous_end), (start, _) in zip(spans, spans[1:])):
        raise _Unsupported("KV cache tensors overlay each other")

    return dtype, views


def _is_lpu_double_die(device) -> bool:
    return torch.device(device).type == "lpu" and is_double_die_enabled()


def _empty_cache_buffer(numel, dtype, device, *, die_affinity: int | None = None):
    """One layer's cache buffer, zeroed.

    On double-die LPU, allocating each layer as a complete single-die buffer
    (``split_dim=None``) with alternating ``die_affinity`` (0/1 across layers)
    keeps HBM usage balanced 50/50 across both dies while eliminating full-pool
    cross-die staging/writeback copies in EVAS Triton KV/Mamba kernels and
    preventing multi-GB staging buffers inside LPUGraph memory pools.
    """
    if die_affinity is not None and _is_lpu_double_die(device):
        buf = torch.ops.lpu.empty_with_format(
            [numel],
            dtype=dtype,
            device=device,
            split_dim=None,
            die_affinity=int(die_affinity) % 2,
        )
        buf.zero_()
        return buf
    return torch.zeros(numel, dtype=dtype, device=device)


def _plan_states(kv_cache_config, mamba_tensors, device):
    """Validate the Mamba side of a hybrid config; allocate nothing yet.

    Returns ``(plans, n_layers, num_blocks)`` where each plan is one (slot,
    state) array description ``(shape, dtype, inner, contiguous strides)``.
    The T-11 workaround keeps one dense double-die array per array with a
    tight block stride (``inner``), ignoring page padding, so anything the
    upstream pool expresses differently -- align mode, speculative or
    prefill-checkpoint blocks, host-resident tensors, disagreeing groups --
    falls back to the upstream allocator instead of mis-binding.
    """
    spec0 = mamba_tensors[0][1]
    shapes0 = tuple(tuple(int(v) for v in shape) for shape in spec0.shapes)
    dtypes0 = tuple(spec0.dtypes)
    if not shapes0 or len(shapes0) != len(dtypes0):
        raise _Unsupported("mamba spec has no usable state shapes")
    n_layers = len(mamba_tensors[0][0].layers)
    num_blocks = kv_cache_config.num_blocks_of(mamba_tensors[0][0])
    for tensor, spec in mamba_tensors:
        # Resident modes we can bind: "none" and "align". Align only pads the
        # upstream page; our state arrays are addressed by block id and keep a
        # tight block stride, which stays consistent. Speculative/checkpoint
        # blocks below remain upstream-only.
        if hasattr(spec, "mamba_cache_mode"):
            if spec.mamba_cache_mode not in ("none", "align"):
                raise _Unsupported(f"mamba_cache_mode={spec.mamba_cache_mode!r}")
            policy = spec
        else:
            # In 0.36 the manager owns checkpoint/speculative allocation.
            group_id, _ = _layer_spec(kv_cache_config, tensor)
            policy = kv_cache_config.kv_cache_groups[group_id].manager_config.params
        if policy.num_speculative_blocks or policy.num_prefill_checkpoint_blocks:
            raise _Unsupported("mamba speculative/checkpoint blocks")
        if getattr(tensor, "host_resident", False):
            raise _Unsupported("host-resident mamba tensor")
        if tuple(tuple(int(v) for v in shape) for shape in spec.shapes) != shapes0:
            raise _Unsupported("mamba groups disagree on state shapes")
        if tuple(spec.dtypes) != dtypes0:
            raise _Unsupported("mamba groups disagree on state dtypes")
        if len(tensor.layers) != n_layers:
            raise _Unsupported("mamba groups disagree on layer count")
        if kv_cache_config.num_blocks_of(tensor) != num_blocks:
            raise _Unsupported("mamba groups disagree on block count")
    plans = []
    for shape, dtype in zip(shapes0, dtypes0):
        inner = int(prod(shape))
        cstrides = tuple(int(s) for s in torch.empty(shape).stride())
        plans.append((shape, dtype, inner, cstrides))
    return plans, n_layers, num_blocks


def _build_states(plans, n_layers, num_blocks, device):
    """Allocate the dense state arrays and their per-layer placeholders."""
    slots = []
    for slot_idx in range(n_layers):
        views = []
        segments = []
        for shape, dtype, inner, cstrides in plans:
            buf = _empty_cache_buffer(
                num_blocks * inner, dtype, device, die_affinity=slot_idx % 2
            )
            views.append(buf.as_strided((num_blocks, *shape), (inner, *cstrides), 0))
            # One segment per array: block b sits at b * inner, page = inner.
            segments.append((buf, num_blocks, [(0, inner, inner)]))
        # The bind hook installs these exact views, so the zeroer can recover
        # the slot's backing geometry from the bound Mamba cache.
        views[0]._evas_state_segments = segments
        slots.append(tuple(views))
    return slots


def _mamba_state_layout(plans):
    """Compute 16-byte-aligned per-block byte offsets and total bytes for Mamba states."""
    from vllm.utils.torch_utils import get_dtype_size

    offsets = []
    cursor = 0
    max_align = 4
    for shape, dtype, inner, cstrides in plans:
        itemsize = get_dtype_size(dtype)
        align = max(16, itemsize)
        max_align = max(max_align, itemsize)
        cursor = ((cursor + align - 1) // align) * align
        offsets.append((shape, dtype, inner, cstrides, itemsize, cursor))
        cursor += inner * itemsize
    return offsets, cursor, max_align


def _can_share_hybrid_buffers(
    views, attn_dtype, plans, n_layers, mamba_num_blocks, kv_cache_config
):
    """Whether Attention and Mamba groups overlay the same per-slot backing buffers."""
    from vllm.utils.torch_utils import get_dtype_size

    if len(views) != n_layers:
        return False
    if kv_cache_config.num_blocks != mamba_num_blocks:
        return False
    attn_itemsize = get_dtype_size(attn_dtype)
    state_layout, mamba_block_bytes, _ = _mamba_state_layout(plans)
    req_itemsizes = {attn_itemsize} | {entry[4] for entry in state_layout}
    for _name, _shape, _strides, _extent, mgr_stride_bytes in views:
        if mgr_stride_bytes < mamba_block_bytes:
            return False
        if any(mgr_stride_bytes % sz != 0 for sz in req_itemsizes):
            return False
    return True


def _build_shared_hybrid(views, attn_dtype, plans, num_blocks, device):
    """Allocate ONE single-die buffer per slot shared by Attention and Mamba groups.

    In vLLM's hybrid KV cache, Attention and Mamba groups overlay the same
    physical block pool (a block id is owned by at most one group at a time).
    Sharing one ``split_dim=None`` buffer per slot (alternating ``die_affinity``
    0/1 across slots) keeps memory strictly at 1.0x the planned KV budget while
    giving every Attention and Mamba Triton kernel zero-staging single-die access.
    """
    from vllm.utils.torch_utils import get_dtype_size

    attn_itemsize = get_dtype_size(attn_dtype)
    state_layout, _, max_itemsize = _mamba_state_layout(plans)
    buf_align = max(attn_itemsize, max_itemsize)

    attn_caches = {}
    slots = []
    for slot_idx, (name, shape, strides, extent, mgr_stride_bytes) in enumerate(views):
        raw_bytes = max(extent * attn_itemsize, num_blocks * mgr_stride_bytes)
        buf_bytes = ((raw_bytes + buf_align - 1) // buf_align) * buf_align
        buf = _empty_cache_buffer(
            buf_bytes // attn_itemsize,
            attn_dtype,
            device,
            die_affinity=slot_idx % 2,
        )
        attn_caches[name] = torch.as_strided(buf, shape, strides, 0)
        mgr_stride_elems = mgr_stride_bytes // attn_itemsize
        # Zeroing a reused manager block must cover the full manager block
        # stride (not just the attention page) so overlaid Mamba state tails
        # cannot carry stale bytes across requests.
        state_views = []
        for s_shape, s_dtype, _inner, s_cstrides, s_itemsize, s_off_bytes in state_layout:
            typed = buf if s_dtype == attn_dtype else buf.view(s_dtype)
            state_views.append(
                typed.as_strided(
                    (num_blocks, *s_shape),
                    (mgr_stride_bytes // s_itemsize, *s_cstrides),
                    s_off_bytes // s_itemsize,
                )
            )
        state_views[0]._evas_state_segments = [
            (buf, num_blocks, [(0, mgr_stride_elems, mgr_stride_elems)])
        ]
        slots.append(tuple(state_views))
    return attn_caches, slots


def _allocate_kv_cache_native(
    kv_cache_config, device, layout, kernel_block_sizes=None
):
    """Dtype-native, per-layer replacement for ``allocate_kv_cache``."""
    from vllm.v1.kv_cache_interface import MambaSpec

    if not kv_cache_config.kv_cache_tensors:
        return {}
    try:
        mamba = []
        for tensor in kv_cache_config.kv_cache_tensors:
            _group_id, spec = _layer_spec(kv_cache_config, tensor)
            if isinstance(spec, MambaSpec):
                # MambaSpec inherits ``has_layer_views=True`` but has no
                # element dtype; its state is planned separately.
                mamba.append((tensor, spec))
            elif not getattr(spec, "has_layer_views", False):
                raise _Unsupported(f"{type(spec).__name__} addresses raw storage")
        dtype, views = _plan(kv_cache_config, layout, kernel_block_sizes)
        state_plans = _plan_states(kv_cache_config, mamba, device) if mamba else None
    except _Unsupported as exc:
        logger.debug("evas: keeping the int8 KV pool (%s)", exc)
        return _ORIGINAL(kv_cache_config, device, layout, kernel_block_sizes)

    kv_caches = {}
    if state_plans is not None and _can_share_hybrid_buffers(
        views, dtype, *state_plans, kv_cache_config
    ):
        plans, _n_layers, num_blocks = state_plans
        attn_caches, slots = _build_shared_hybrid(
            views, dtype, plans, num_blocks, device
        )
        kv_caches.update(attn_caches)
        for tensor, _spec in mamba:
            for i, name in enumerate(tensor.layers):
                ph = torch.empty((1, 1, 1, 1), dtype=torch.int8, device=device)
                ph._evas_states = slots[i]
                kv_caches[name] = ph
        logger.info(
            "evas: allocated %d shared single-die hybrid KV+Mamba slot buffers "
            "(num_blocks=%d, alternating die_affinity=0/1)",
            len(views),
            num_blocks,
        )
        return kv_caches

    if state_plans is not None:
        plans, n_layers, num_blocks = state_plans
        slots = _build_states(plans, n_layers, num_blocks, device)
        for tensor, _spec in mamba:
            for i, name in enumerate(tensor.layers):
                # 4-D int8 placeholder: ``map_kv_cache_to_kernel_blocks`` reads
                # shape[-2] and returns it unchanged for mamba (kernel rows 1).
                ph = torch.empty((1, 1, 1, 1), dtype=torch.int8, device=device)
                ph._evas_states = slots[i]
                kv_caches[name] = ph
    for layer_idx, (name, shape, strides, extent, _mgr_stride_bytes) in enumerate(views):
        buf = _empty_cache_buffer(
            extent, dtype, device, die_affinity=layer_idx % 2
        )
        # Each layer owns its buffer, so the layer starts at the buffer base;
        # ``tensor.offset`` only located it inside the shared pool.
        kv_caches[name] = torch.as_strided(buf, shape, strides, 0)
    return kv_caches


def _install_mamba_bind() -> None:
    """Let ``MambaBase.bind_kv_cache`` install the dense state arrays."""
    from vllm.model_executor.layers.mamba.abstract import MambaBase

    original = MambaBase.bind_kv_cache
    if is_patched(original, "_evas_states_bind"):
        return

    @functools.wraps(original)
    def bind(self, kv_cache):
        states = getattr(kv_cache, "_evas_states", None)
        if states is not None:
            self.kv_cache = tuple(states)
            return None
        return original(self, kv_cache)

    mark_patched(bind, "_evas_states_bind")
    record_binding(MambaBase, "bind_kv_cache")
    MambaBase.bind_kv_cache = bind
    logger.debug("evas: MambaBase.bind_kv_cache serves dense state arrays")


def patch_kv_cache_alloc() -> None:
    """Install the per-layer dtype-native allocator (idempotent)."""
    global _ORIGINAL
    from vllm.platforms import current_platform
    from vllm.v1.worker import utils as worker_utils

    if current_platform.is_rocm():
        # Upstream pads the pool to a 4096-byte page for MoRIIO registration;
        # that geometry has no LPU meaning and this patch would drop it.
        return
    original = worker_utils.allocate_kv_cache
    if is_patched(original, "_evas_per_layer"):
        # Another install already owns allocation; the bind hook is still
        # needed so state-array placeholders are not handed to the upstream
        # binder.
        _install_mamba_bind()
        return

    _ORIGINAL = original
    replacement = functools.wraps(original)(_allocate_kv_cache_native)
    mark_patched(replacement, "_evas_per_layer")
    record_binding(worker_utils, "allocate_kv_cache")
    worker_utils.allocate_kv_cache = replacement
    rebind({"allocate_kv_cache": (original, replacement)})
    _install_mamba_bind()
