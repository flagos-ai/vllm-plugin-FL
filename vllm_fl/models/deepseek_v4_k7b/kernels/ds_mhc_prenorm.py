# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Install a guarded, split-preserving mHC GEMM for the C550 deployment."""

from functools import wraps

import torch
from ds_mhc_parts import run


def install():
    from vllm_metax.utils import deep_gemm

    native = deep_gemm.tf32_hc_prenorm_gemm
    if getattr(native, "_dsv4_prenorm", False):
        return

    @wraps(native)
    def projected(x, fn, out, sqrsum, num_split):
        m, k = x.shape if x.ndim == 2 else (-1, -1)
        parts = 16 if k == 7168 or m >= 512 else 64
        if (
            1 <= m <= 1024
            and k in (7168, 28672)
            and num_split == parts
            and x.is_cuda
            and torch.cuda.current_device() == x.device.index
            and x.dtype == torch.bfloat16
            and fn.shape == (24, k)
            and out.shape == (parts, m, 24)
            and sqrsum.shape == (parts, m)
            and all(t.dtype == torch.float32 for t in (out, fn, sqrsum))
            and all(
                t.device == x.device and t.is_contiguous() for t in (x, fn, out, sqrsum)
            )
        ):
            run(x, fn, out, sqrsum, num_split, 0, 32 if m < 64 else 64, 64, 4)
            return
        return native(x, fn, out, sqrsum, num_split)

    projected._dsv4_prenorm = True
    deep_gemm.tf32_hc_prenorm_gemm = projected
