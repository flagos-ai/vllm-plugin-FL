# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Isolated inference copy_ candidate for proven disjoint views and ultra-low-overhead D2D/H2D dispatch (v5).

- Direct CompiledKernel.run for ALL same-dtype contiguous D2D copies up to _FLAT_COPY_MAX_ELEMS.
- Direct CompiledKernel.run 2D inner-contiguous row-strided copy kernel for constant_pad_nd
  (e.g. [1024, 16, 512] -> [1024, 16, 576]) avoiding generic 3D PointwiseDynamic divmod overhead.
"""

import importlib
import math

import torch
import triton
import triton.language as tl
from ds_triton_fast import FastTritonKernel

_copy = importlib.import_module("flag_gems.ops.copy")
_FALLBACK_KEYSET = _copy._FALLBACK_KEYSET
_FALLBACK_COPY = torch.ops.aten.copy_.default
_FLAT_COPY_BLOCK = _copy._FLAT_COPY_BLOCK
_FLAT_COPY_MAX_ELEMS = _copy._FLAT_COPY_MAX_ELEMS
_FLAT_COPY_KERNEL = _copy._flat_copy_kernel
_COPY_KERNEL = _copy._copy_kernel
_COPY_TO_BOOL_KERNEL = _copy._copy_to_bool_kernel
_COPY_TO_NARROW_INT_KERNEL = _copy._copy_to_narrow_int_kernel
_NARROW_INT_DTYPES = _copy._NARROW_INT_DTYPES
_CURRENT_DEVICE = _copy._current_device
_IS_ALIAS_OF = torch._C._is_alias_of
_GET_STREAM = triton.runtime.driver.active.get_current_stream
_RT_KNOBS = triton.knobs.runtime
_Tensor = torch.Tensor
_STRIDED = torch.strided

_REAL_FAST_DTYPES = frozenset(
    (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.bool,
    )
)

_FLAT_CACHE = {}
_LAST_FLAT_COMPILED = None


@triton.jit
def _dsv4_copy_2d_row_kernel(
    SRC,
    DST,
    ROWS,
    COLS,
    SRC_ROW_STRIDE,
    DST_ROW_STRIDE,
    BLOCK_COLS: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    s_off = row * SRC_ROW_STRIDE + col
    d_off = row * DST_ROW_STRIDE + col
    if NEED_MASK:
        m = col < COLS
        val = tl.load(SRC + s_off, mask=m)
        tl.store(DST + d_off, val, mask=m)
    else:
        val = tl.load(SRC + s_off)
        tl.store(DST + d_off, val)


_ROW_COPY_LAUNCHER = FastTritonKernel(_dsv4_copy_2d_row_kernel, num_warps=4)


def _interval(tensor):
    start = tensor.storage_offset() * tensor.element_size()
    span = 1 + sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    return start, start + span * tensor.element_size()


def _writes_distinct_elements(tensor):
    span = 1
    dimensions = sorted(
        (stride, size)
        for stride, size in zip(tensor.stride(), tensor.shape)
        if size > 1
    )
    for stride, size in dimensions:
        if stride < span:
            return False
        span += (size - 1) * stride
    return True


def _disjoint_views(dst, src):
    dst_first, dst_end = _interval(dst)
    src_first, src_end = _interval(src)
    if dst_end <= src_first or src_end <= dst_first:
        return True
    active_strides = [
        stride
        for view in (dst, src)
        for size, stride in zip(view.shape, view.stride())
        if size > 1
    ]
    step = math.gcd(*active_strides)
    return step > 1 and (dst.storage_offset() - src.storage_offset()) % step != 0


def _try_2d_row_layout(tensor):
    """If tensor is a 2D-collapsible row-strided view (inner stride == 1, outer dims contiguous
    except one row stride), return (rows, cols, row_stride); else None."""
    ndim = tensor.ndim
    if ndim < 2:
        return None
    shape = tensor.shape
    stride = tensor.stride()
    if stride[-1] != 1:
        return None
    # Collapse contiguous trailing dims into cols
    cols = shape[-1]
    d = ndim - 2
    while d >= 0 and stride[d] == cols:
        cols *= shape[d]
        d -= 1
    if d < 0:
        return None  # fully contiguous
    row_stride = stride[d]
    if row_stride < cols:
        return None
    rows = shape[d]
    expected = row_stride * rows
    d -= 1
    while d >= 0:
        if shape[d] > 1:
            if stride[d] != expected:
                return None
            rows *= shape[d]
            expected *= shape[d]
        d -= 1
    return rows, cols, row_stride


def _launch_flat_fast(dst, src, numel, dev_idx, dtype):
    """Launch FlagGems' exact _flat_copy_kernel via direct CompiledKernel.run."""
    global _LAST_FLAT_COMPILED
    if (
        _CURRENT_DEVICE is not None
        and dev_idx is not None
        and _CURRENT_DEVICE() != dev_idx
    ):
        _copy._flat_copy(dst, src, False, numel)
        return
    need_mask = (numel % _FLAT_COPY_BLOCK) != 0
    key = (
        dev_idx,
        dtype,
        (src.data_ptr() & 15) == 0,
        (dst.data_ptr() & 15) == 0,
        numel == 1,
        (numel & 15) == 0,
        need_mask,
    )
    entry = _FLAT_CACHE.get(key)
    grid0 = (numel + _FLAT_COPY_BLOCK - 1) // _FLAT_COPY_BLOCK
    if entry is not None:
        run_fn, fn_handle, pmeta, ck = entry
        _LAST_FLAT_COMPILED = ck
        run_fn(
            grid0,
            1,
            1,
            _GET_STREAM(dev_idx),
            fn_handle,
            pmeta,
            None,
            _RT_KNOBS.launch_enter_hook,
            _RT_KNOBS.launch_exit_hook,
            src,
            dst,
            numel,
            _FLAT_COPY_BLOCK,
            need_mask,
        )
        return
    ck = _FLAT_COPY_KERNEL[(grid0,)](src, dst, numel, _FLAT_COPY_BLOCK, need_mask)
    _LAST_FLAT_COMPILED = ck
    if ck is not None and hasattr(ck, "run"):
        ck._init_handles()
        _FLAT_CACHE[key] = (ck.run, ck.function, ck.packed_metadata, ck)


def copy_(dst, src, non_blocking=False):
    if type(src) is not _Tensor:
        return _copy.copy_(dst, src, non_blocking=non_blocking)

    # Fast H2D / D2H / cross-device exit
    dst_dev = dst.device
    if dst_dev != src.device or dst_dev.type != "cuda":
        return _FALLBACK_COPY.redispatch(_FALLBACK_KEYSET, dst, src, non_blocking)

    dst_dt = dst.dtype
    src_dt = src.dtype
    if (
        dst_dt in _REAL_FAST_DTYPES
        and src_dt in _REAL_FAST_DTYPES
        and dst.shape == src.shape
        and dst.layout == _STRIDED
        and src.layout == _STRIDED
        and not dst._is_zerotensor()
        and not src._is_zerotensor()
        and not dst.is_neg()
        and not src.is_neg()
    ):
        numel = dst.numel()
        if numel == 0:
            return dst
        if (
            dst.is_contiguous()
            and src.is_contiguous()
            and numel <= _FLAT_COPY_MAX_ELEMS
        ):
            if _IS_ALIAS_OF(dst, src):
                if dst.storage_offset() == src.storage_offset() and dst_dt == src_dt:
                    return dst
                if not _disjoint_views(dst, src):
                    return _FALLBACK_COPY.redispatch(
                        _FALLBACK_KEYSET, dst, src, non_blocking
                    )
            if dst_dt == src_dt:
                _launch_flat_fast(dst, src, numel, dst_dev.index, dst_dt)
                return dst
            if dst_dt == torch.bool:
                _COPY_TO_BOOL_KERNEL(src, out0=dst)
            elif src_dt.is_floating_point and dst_dt in _NARROW_INT_DTYPES:
                _COPY_TO_NARROW_INT_KERNEL(src, out0=dst)
            else:
                _COPY_KERNEL(src, out0=dst)
            return dst

        # Fast 2D inner-contiguous row-strided copy (e.g., constant_pad_nd [1024,16,512]->[1024,16,576])
        if dst_dt == src_dt and not _IS_ALIAS_OF(dst, src) and numel <= 2**31 - 1:
            d_cont = dst.is_contiguous()
            s_cont = src.is_contiguous()
            if s_cont and not d_cont:
                lay = _try_2d_row_layout(dst)
                if lay is not None:
                    rows, cols, dst_rs = lay
                    src_rs = cols
                    block_cols = min(1024, triton.next_power_of_2(cols))
                    need_mask = (cols % block_cols) != 0
                    dev_idx = dst_dev.index
                    gy = (cols + block_cols - 1) // block_cols
                    key = (
                        dev_idx,
                        dst_dt,
                        block_cols,
                        need_mask,
                        (src.data_ptr() & 15) == 0,
                        (dst.data_ptr() & 15) == 0,
                        rows == 1,
                        (rows & 15) == 0,
                        cols == 1,
                        (cols & 15) == 0,
                        src_rs == 1,
                        (src_rs & 15) == 0,
                        dst_rs == 1,
                        (dst_rs & 15) == 0,
                    )
                    _ROW_COPY_LAUNCHER.launch(
                        dev_idx,
                        rows,
                        gy,
                        1,
                        key,
                        src,
                        dst,
                        rows,
                        cols,
                        src_rs,
                        dst_rs,
                        block_cols,
                        need_mask,
                    )
                    return dst
            elif d_cont and not s_cont:
                lay = _try_2d_row_layout(src)
                if lay is not None:
                    rows, cols, src_rs = lay
                    dst_rs = cols
                    block_cols = min(1024, triton.next_power_of_2(cols))
                    need_mask = (cols % block_cols) != 0
                    dev_idx = dst_dev.index
                    gy = (cols + block_cols - 1) // block_cols
                    key = (
                        dev_idx,
                        dst_dt,
                        block_cols,
                        need_mask,
                        (src.data_ptr() & 15) == 0,
                        (dst.data_ptr() & 15) == 0,
                        rows == 1,
                        (rows & 15) == 0,
                        cols == 1,
                        (cols & 15) == 0,
                        src_rs == 1,
                        (src_rs & 15) == 0,
                        dst_rs == 1,
                        (dst_rs & 15) == 0,
                    )
                    _ROW_COPY_LAUNCHER.launch(
                        dev_idx,
                        rows,
                        gy,
                        1,
                        key,
                        src,
                        dst,
                        rows,
                        cols,
                        src_rs,
                        dst_rs,
                        block_cols,
                        need_mask,
                    )
                    return dst

    if not _IS_ALIAS_OF(dst, src):
        return _copy.copy_(dst, src, non_blocking=non_blocking)
    if (
        not _copy._can_use_triton(dst, src)
        or not 0 < dst.numel() <= 2**31 - 1
        or dst.shape != src.shape
        or dst_dt != src_dt
        or dst._is_zerotensor()
        or src._is_zerotensor()
        or any(stride < 0 for stride in (*dst.stride(), *src.stride()))
        or not _writes_distinct_elements(dst)
    ):
        return _copy.copy_(dst, src, non_blocking=non_blocking)
    if not _disjoint_views(dst, src):
        return _copy.copy_(dst, src, non_blocking=non_blocking)
    plan = _copy._flat_copy_plan(dst, src)
    if plan is not None:
        _copy._flat_copy(dst, src, *plan)
    else:
        _COPY_KERNEL.instantiate(src.ndim)(src, out0=dst)
    return dst


def install():
    library = torch.library.Library("aten", "IMPL")
    library.impl("copy_", copy_, "CUDA")
    return library
