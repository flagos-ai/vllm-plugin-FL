# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Write the real FlagGems integer subtraction directly to the supplied output."""

import importlib

import torch

LIBRARY = None
SELECT = torch._C.DispatchKey.BackendSelect
SUB_OUT = torch.ops.aten.sub.out
_SUB_FUNC = None


def _partial_overlap(start, other, byte_count):
    return 0 < abs(start - other) < byte_count


def _eligible(a, b, out, alpha):
    if (
        not a.is_cuda
        or a.device != b.device
        or a.device != out.device
        or not (a.dtype == b.dtype == out.dtype == torch.int32)
        or type(alpha) is not int
        or not -(1 << 31) <= alpha < (1 << 31)
    ):
        return False
    if a.shape != b.shape or a.shape != out.shape:
        return False
    if any(
        x.layout != torch.strided
        or not x.is_contiguous()
        or x.is_neg()
        or x._is_zerotensor()
        for x in (a, b, out)
    ):
        return False
    size = out.numel() * out.element_size()
    dest = out.data_ptr()
    return not any(_partial_overlap(dest, x.data_ptr(), size) for x in (a, b))


def _sub_out(keyset, a, b, *, alpha=1, out):
    if not _eligible(a, b, out, alpha):
        return SUB_OUT.redispatch(keyset.remove(SELECT), a, b, alpha=alpha, out=out)
    if out.numel():
        _SUB_FUNC(a, b, alpha, out0=out)
    return out


def install():
    global LIBRARY, _SUB_FUNC
    if LIBRARY is None:
        if importlib.import_module("flag_gems").vendor_name != "metax":
            raise RuntimeError("DSv4 C550 sub.out requires the MetaX FlagGems backend")
        _SUB_FUNC = importlib.import_module("flag_gems.ops.sub").sub_func
        library = torch.library.Library("aten", "IMPL", "BackendSelect")
        library.impl("sub.out", _sub_out, with_keyset=True)
        LIBRARY = library
    return LIBRARY
