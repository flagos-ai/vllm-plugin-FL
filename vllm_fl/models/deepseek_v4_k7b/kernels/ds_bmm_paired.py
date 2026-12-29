# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Use the existing MetaX FlagGems strided mm_out for each batch and write one final output."""

import importlib

import torch
from ds_bmm_strided import BMM, SELECT, _eligible

METAX = importlib.import_module("flag_gems.runtime.backend._metax.ops.mm")
LIBRARY = None


def _dispatch(keyset, a, b):
    if not _eligible(a, b):
        return BMM.redispatch(keyset.remove(SELECT), a, b)
    result = torch.empty(
        (a.size(0), a.size(1), b.size(2)), dtype=a.dtype, device=a.device
    )
    for index in range(a.size(0)):
        # These are views into the existing bmm tensors. The actual W strides are
        # [1,4096], which mm_out accepts without its doubly-strided packing path.
        METAX.mm_out(a[index], b[index], out=result[index])
    return result


def install():
    global LIBRARY
    if LIBRARY is None:
        if importlib.import_module("flag_gems").vendor_name != "metax":
            raise RuntimeError("Expected MetaX FlagGems")
        library = torch.library.Library("aten", "IMPL", "BackendSelect")
        library.impl("bmm", _dispatch, with_keyset=True)
        LIBRARY = library
    return LIBRARY
