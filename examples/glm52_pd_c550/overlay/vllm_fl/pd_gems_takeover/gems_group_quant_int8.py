# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .gems_reciprocal_metax_compat import hardware_rcp

tl.core.nv_to_maca_map["llvm.rint.f32"] = "llvm.rint.f32"


@tl.core.extern
def native_rint(x, _builder=None):
    return tl.core.extern_elementwise(
        "",
        "",
        [x],
        {(tl.float32,): ("llvm.rint.f32", tl.float32)},
        is_pure=True,
        _builder=_builder,
    )


native_rint.__module__ = libdevice.__name__


@triton.jit
def _per_token_int8_kernel(
    y_ptr,
    y_q_ptr,
    y_s_ptr,
    group_size,
    y_row_stride,
    BLOCK: tl.constexpr,
):
    # One group per row.
    row = tl.program_id(0)
    y_ptr += row * y_row_stride
    y_q_ptr += row * group_size
    y_s_ptr += row

    cols = tl.arange(0, BLOCK)
    mask = cols < group_size

    y = tl.load(y_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    # Match mcoplib's BF16 dynamic INT8 optimized branches exactly.
    _absmax = tl.max(tl.where(y == y, tl.abs(y), 0.0))
    factor = tl.full((), 0x3F8020407F5B86B8, tl.uint64).to(tl.float64, bitcast=True)
    y_s = (_absmax.to(tl.float64) * factor).to(tl.float32)
    inverse = hardware_rcp(_absmax) * 127.0
    scaled = y * tl.where(_absmax == 0.0, 0.0, inverse)
    rounded = native_rint(scaled)
    rounded = tl.where(rounded == rounded, rounded, 0.0)
    y_q = tl.clamp(rounded, -127.0, 127.0).to(y_q_ptr.dtype.element_ty)

    tl.store(y_q_ptr + cols, y_q, mask=mask)
    tl.store(y_s_ptr, y_s)


def per_token_int8_metax_compat(x):
    n, k = x.shape
    q = torch.empty_like(x, dtype=torch.int8)
    scale = torch.empty((n, 1), device=x.device, dtype=torch.float32)
    block = triton.next_power_of_2(k)
    # Batch measurements on C550; fixed policy, no service environment knobs.
    warps = 1 if k == 128 else min(max(block // 256, 1), 8)
    if n <= 25 and k in (768, 1024):
        warps = 8
    elif n <= 25 and k == 2048:
        warps = 4
    elif n >= 1024:
        warps = 1 if k <= 1024 else (2 if k == 2048 else (4 if n >= 4096 else 8))
    _per_token_int8_kernel[(n,)](
        x,
        q,
        scale,
        k,
        x.stride(0),
        BLOCK=block,
        num_warps=warps,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return q, scale
