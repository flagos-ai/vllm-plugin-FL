# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BAAI. All rights reserved.
"""Fused gate/up projection + SiLU-and-mul for MetaX.

In the compiled decoder layer ``gate_up_proj`` is an external GEMM (FlagGems), so inductor
cannot fuse ``SiluAndMul`` into it: the [M, 2H] GEMM output is written, read back by a
separate ``triton_poi_fused_mul_silu`` kernel and the [M, H] result written again.
``fl_gate_up_silu`` computes both halves in one GEMM and applies the activation in its
epilogue, so the intermediate never reaches memory.

The kernel keeps FlagGems' ``mm_kernel_nt`` structure and table config (BLOCK_M / BLOCK_N /
BLOCK_K, MetaX pipeline / scenario options): one B tile and one dot per K step. Only the B
columns are permuted, column 2j holding gate row n + j and column 2j + 1 up row H + n + j, so
each output tile needs both halves of the same accumulator, which ``tl.split`` separates in
registers. A separate dual-accumulator kernel (two B tiles, two dots) was 1.9-2.6x slower on
C500: it breaks the vendor-style software pipeline. Gate and up are rounded to the output dtype
as the GEMM store did and combined with inductor's formula, so the result is bit-identical to
GEMM + inductor activation (checked at M = 33 ... 2112).
"""

import torch
import triton
import triton.language as tl

from vllm_fl.dispatch.backends.vendor.metax.impl.fused_decode import _flaggems_metax_mm


@triton.jit
def _gate_up_silu_kernel(
    A,            # [M, K] activations
    W,            # [2H, K] merged gate/up weight (row-major, the NT layout)
    C,            # [M, H] output
    M,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,   # B tile columns; one tile yields BLOCK_N // 2 outputs
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    HALF: tl.constexpr = BLOCK_N // 2
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = H // HALF
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + pid % group_size
    pid_n = pid % width // group_size

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    if EVEN_M:
        ram = tl.max_contiguous(tl.multiple_of(rm, BLOCK_M), BLOCK_M)
    else:
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    rbn = pid_n * HALF + cols // 2 + (cols % 2) * H
    rk = tl.arange(0, BLOCK_K)
    a_ptrs = A + ram[:, None] * K + rk[None, :]
    b_ptrs = W + rk[:, None] + rbn[None, :] * K
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K // BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32, allow_tf32=False)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K

    gate, up = tl.split(tl.reshape(acc, (BLOCK_M, HALF, 2)))
    # the GEMM stored gate/up in the output dtype; the activation kernel loaded them as fp32
    gate = gate.to(C.dtype.element_ty).to(tl.float32)
    up = up.to(C.dtype.element_ty).to(tl.float32)
    out = gate * tl.sigmoid(gate) * up
    rn = pid_n * HALF + tl.arange(0, HALF)
    c_ptrs = C + rm[:, None] * H + rn[None, :]
    if EVEN_M:
        tl.store(c_ptrs, out.to(C.dtype.element_ty))
    else:
        tl.store(c_ptrs, out.to(C.dtype.element_ty), mask=(rm < M)[:, None])


@triton.jit
def _silu_and_mul_kernel(X, C, numel, H: tl.constexpr, BLOCK: tl.constexpr):
    # same arithmetic as inductor's triton_poi_fused_mul_silu for SiluAndMul.forward_native
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    col = offs % H
    row = offs // H
    gate = tl.load(X + (col + 2 * H * row), mask).to(tl.float32)
    up = tl.load(X + (H + col + 2 * H * row), mask).to(tl.float32)
    tl.store(C + offs, gate * tl.sigmoid(gate) * up, mask)


def _fused_config(x, weight, M, N, K):
    """FlagGems' NT table config for this GEMM if the fused kernel can use it, else None."""
    gm = _flaggems_metax_mm()
    if not weight.is_contiguous():
        return None
    name = gm._select_mm_nt_config(x, weight.t(), M, N, K)
    if name is None:
        return None
    cfg = gm._load_mm_nt_table()[0][name]
    if int(cfg.get("SPLIT_K", 1)) > 1 or K % cfg["BLOCK_K"] or (N // 2) % (cfg["BLOCK_N"] // 2):
        return None
    if M > _FUSED_MAX_M and M % cfg["BLOCK_M"]:
        return None  # large ragged M: original GEMM + activation
    return cfg


_FUSED_MAX_M = 512  # ragged M above this measured 0.2-1.2% slower (or unmeasured); multiples of BLOCK_M gain


def fl_gate_up_silu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    M, K = x.shape
    N = weight.shape[0]
    H = N // 2
    out = torch.empty((M, H), device=x.device, dtype=x.dtype)
    if M == 0:
        return out
    x = x if x.is_contiguous() else x.contiguous()
    cfg = _fused_config(x, weight, M, N, K)
    if cfg is not None:
        bm, bn = cfg["BLOCK_M"], cfg["BLOCK_N"]
        _gate_up_silu_kernel[(triton.cdiv(M, bm) * (H // (bn // 2)),)](
            x, weight, out, M, H=H, K=K, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=cfg["BLOCK_K"],
            GROUP_M=8, EVEN_M=(M % bm == 0), num_warps=cfg["num_warps"],
            num_stages=cfg["num_stages"], pipeline=cfg.get("pipeline", "basic"),
            scenario=cfg.get("scenario", ""),
        )
    else:
        merged = torch.mm(x, weight.t())  # FlagGems mm, as gate_up_proj would run
        numel = M * H
        _silu_and_mul_kernel[(triton.cdiv(numel, 1024),)](merged, out, numel, H=H, BLOCK=1024,
                                                          num_warps=4)
    return out


def fl_gate_up_silu_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0] // 2))


_registered = False


def register_fused_gate_up_ops():
    global _registered
    if _registered:
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="fl_gate_up_silu",
        op_func=fl_gate_up_silu,
        mutates_args=[],
        fake_impl=fl_gate_up_silu_fake,
    )
    _registered = True
