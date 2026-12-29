# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""MetaX FlagGems BF16 matmul with an explicit FP32 result, for DSv4-Pro (v2 zero-overhead dispatch)."""

import importlib

import torch

MM = torch.ops.aten.mm
SELECT = torch._C.DispatchKey.BackendSelect
LIBRARY = None
_METAX_MM = None
_FILL_SCALAR = None
_BF16 = torch.bfloat16
_FP32 = torch.float32
_STRIDED = torch.strided
_INT32_LIMIT = 1 << 31


def _fits_offsets(tensor):
    s0, s1 = tensor.shape
    st0, st1 = tensor.stride()
    return (max(0, s0 - 1) * st0 + max(0, s1 - 1) * st1) < _INT32_LIMIT


def _eligible(a, b, dtype):
    return (
        dtype == _FP32
        and a.dtype == _BF16
        and b.dtype == _BF16
        and a.is_cuda
        and a.device == b.device
        and a.ndim == 2
        and b.ndim == 2
        and a.size(1) == b.size(0)
        and a.layout == _STRIDED
        and b.layout == _STRIDED
        and a.size(0) * b.size(1) < _INT32_LIMIT
        and _fits_offsets(a)
        and _fits_offsets(b)
        and not a.is_neg()
        and not b.is_neg()
        and not a._is_zerotensor()
        and not b._is_zerotensor()
    )


def _injective_strides(out):
    s0, s1 = out.shape
    st0, st1 = out.stride()
    if st1 == 1 and st0 >= s1:
        return True
    span = 1
    for stride, size in sorted(((st0, s0), (st1, s1))):
        if size > 1:
            if stride < span:
                return False
            span += (size - 1) * stride
    return True


def _independent_output(a, b, out):
    return (
        out.dtype == _FP32
        and out.device == a.device
        and out.shape == (a.size(0), b.size(1))
        and out.layout == _STRIDED
        and _fits_offsets(out)
        and _injective_strides(out)
        and not out.is_neg()
        and not out._is_zerotensor()
        and not torch._C._is_alias_of(out, a)
        and not torch._C._is_alias_of(out, b)
    )


_SPLITK_DECISION_CACHE = {}


def _compute(a, b, result):
    if result.numel() == 0:
        return result
    if a.size(1) == 0:
        return _FILL_SCALAR(result, 0)
    metax = _METAX_MM
    if a.size(0) == 1:
        a, b, c = b.T, a.T, result.T
    else:
        c = result
    m, k = a.shape
    n = b.size(1)
    if n == 1:
        gemv = (
            metax.gemv_mm_k_parallel
            if metax._gemv_k_parallel_scenario(m, k)
            else metax.gemv_mm
        )
        gemv(a, b, c, m, k)
        return result
    skey = (m, n, k)
    split = _SPLITK_DECISION_CACHE.get(skey, -1)
    if split == -1:
        split = metax._select_two_step_split_k(m, n, k)
        if split is None and metax.splitk_mm_scenario(m, n, k):
            split = metax._generic_two_step_split_k(m, n, k)
        _SPLITK_DECISION_CACHE[skey] = split
    if split is not None:
        return metax.splitk_mm_two_step(a, b, c, m, n, k, split)
    if (
        a.stride(1) == 1
        and a.stride(0) == k
        and b.stride(0) == 1
        and b.stride(1) == k
        and c.stride(1) == 1
        and c.stride(0) == n
    ):
        return metax.general_mm_nt(a, b, c, m, n, k)
    if metax.nn_mm_scenario(a, b, c, m, n, k):
        return metax.general_mm_nn(a, b, c, m, n, k)
    return metax.general_mm(a, b, c, m, n, k)


def _mm(keyset, a, b, out_dtype):
    if not _eligible(a, b, out_dtype):
        return MM.dtype.redispatch(keyset.remove(SELECT), a, b, out_dtype)
    return _compute(
        a, b, torch.empty((a.size(0), b.size(1)), device=a.device, dtype=out_dtype)
    )


def _mm_out(keyset, a, b, out_dtype, *, out):
    if not _eligible(a, b, out_dtype) or not _independent_output(a, b, out):
        return MM.dtype_out.redispatch(keyset.remove(SELECT), a, b, out_dtype, out=out)
    return _compute(a, b, out)


def install():
    global LIBRARY, _METAX_MM, _FILL_SCALAR
    if LIBRARY is None:
        if importlib.import_module("flag_gems").vendor_name != "metax":
            raise RuntimeError(
                "DSv4 mixed-output matmul requires the MetaX FlagGems backend"
            )
        _METAX_MM = importlib.import_module("flag_gems.runtime.backend._metax.ops.mm")
        _FILL_SCALAR = importlib.import_module("flag_gems.ops.fill").fill_scalar_
        library = torch.library.Library("aten", "IMPL", "BackendSelect")
        library.impl("mm.dtype", _mm, with_keyset=True)
        library.impl("mm.dtype_out", _mm_out, with_keyset=True)
        LIBRARY = library
    return LIBRARY
