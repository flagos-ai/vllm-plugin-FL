# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""ID71 only. Test the actual MetaX O-projection einsum and a BF16 M=1 route."""

import torch
import triton
import triton.language as tl


@triton.jit
def dsv4_bmm_one_row_kernel(A, W, OUT, N_TILE: tl.constexpr):
    # 32 partial sums per output, each accumulating 16 vectors of 8 BF16
    # products in ascending order. See the K-index probes in bmm-p2.
    group = tl.program_id(1)
    col = tl.program_id(0) * N_TILE + tl.arange(0, N_TILE)
    x = A + group * 4096
    w = W + (group * 1024 + col[:, None]) * 4096
    k = tl.arange(0, 256)
    lanes = tl.full((N_TILE, 32), 0.0, tl.float32)
    for part in range(16):
        off = part * 256 + k
        a = tl.load(x + off).to(tl.float32)
        b = tl.load(w + off[None, :]).to(tl.float32)
        prod = a[None, :] * b
        even, odd = tl.split(tl.reshape(prod, (N_TILE, 32, 4, 2)))
        p0, p2 = tl.split(tl.reshape(even, (N_TILE, 32, 2, 2)))
        p1, p3 = tl.split(tl.reshape(odd, (N_TILE, 32, 2, 2)))
        v0, v4 = tl.split(p0)
        v1, v5 = tl.split(p1)
        v2, v6 = tl.split(p2)
        v3, v7 = tl.split(p3)
        lanes = (((((((lanes + v0) + v1) + v2) + v3) + v4) + v5) + v6) + v7
    values = tl.reshape(lanes, (N_TILE, 4, 8))
    for i in tl.static_range(3):
        pair = tl.permute(tl.reshape(values, (N_TILE, 4, 2, 4 >> i)), (0, 1, 3, 2))
        lo, hi = tl.split(pair)
        values = lo + hi
    pairs0, pairs1 = tl.split(tl.reshape(values, (N_TILE, 2, 2)))
    block0, block2 = tl.split(pairs0)
    block1, block3 = tl.split(pairs1)
    result = ((block0 + block3) + block2) + block1
    tl.store(OUT + group * 1024 + col, result.to(tl.bfloat16))


def eligible(a, b):
    # Singleton M can have a noncanonical stride after the input transpose.
    return (
        a.shape == (2, 1, 4096)
        and b.shape == (2, 4096, 1024)
        and a.dtype == b.dtype == torch.bfloat16
        and a.is_cuda
        and b.device == a.device
        and a.device.index == torch.cuda.current_device()
        and a.layout == b.layout == torch.strided
        and a.is_contiguous()
        and b.stride() == (4194304, 1, 4096)
        and not a.is_neg()
        and not b.is_neg()
        and not a._is_zerotensor()
        and not b._is_zerotensor()
    )


def compute(config, a, b):
    result = torch.empty((2, 1, 1024), dtype=a.dtype, device=a.device)
    tile, warps = config
    dsv4_bmm_one_row_kernel[(1024 // tile, 2)](
        a, b, result, tile, num_warps=warps, num_stages=1
    )
    return result


def install(config):
    op = torch.ops.aten.bmm.default
    select = torch._C.DispatchKey.BackendSelect

    def dispatch(keys, a, b):
        if eligible(a, b):
            return compute(config, a, b)
        return op.redispatch(keys.remove(select), a, b)

    library = torch.library.Library("aten", "IMPL", "BackendSelect")
    library.impl("bmm", dispatch, with_keyset=True)
    return library
