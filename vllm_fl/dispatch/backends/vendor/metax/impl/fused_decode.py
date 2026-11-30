# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BAAI. All rights reserved.
"""Fused QKV-projection epilogue for MetaX: split-K reduce + neox RoPE + q/k/v split.

In the compiled decoder layer, ``qkv_proj`` is an external GEMM (FlagGems), so inductor
cannot fuse anything into it. At decode sizes the GEMM runs as split-K (fp32 partials + a
reduce kernel) and is followed by two separate RoPE kernels for q and k: three small,
latency-bound kernels per layer. ``fl_qkv_rope`` replaces them with one epilogue kernel
that sums the partials, rounds to the GEMM output dtype exactly as the reduce kernel did,
applies RoPE to the q/k heads and writes q, k, v.

At other sizes the GEMM runs normally and the same epilogue kernel reads its output, so
prefill keeps a single fused RoPE kernel as well.
"""

import sys

import torch
import triton
import triton.language as tl


@triton.jit
def _qkv_rope_epilogue_kernel(
    P,            # fp32 partials [SPLIT, M, N] or bf16 GEMM output [M, N]
    MN,           # M * N (partial stride)
    POS,          # int64 [M]
    CS,           # cos_sin_cache [max_pos, D] (first half cos, second half sin)
    Q,            # [M, NQ * D]
    K,            # [M, NKV * D]
    V,            # [M, NKV * D]
    N,
    stride_cs,
    NQ: tl.constexpr,
    NKV: tl.constexpr,
    D: tl.constexpr,
    SPLIT: tl.constexpr,
    PARTIAL: tl.constexpr,
):
    m = tl.program_id(0)
    h = tl.program_id(1)
    HALF: tl.constexpr = D // 2
    offs = tl.arange(0, HALF)
    base = m.to(tl.int64) * N + h * D
    if PARTIAL:
        a1 = tl.zeros((HALF,), tl.float32)
        a2 = tl.zeros((HALF,), tl.float32)
        for s in range(SPLIT):  # same order as the split-K reduce kernel
            a1 += tl.load(P + s * MN + base + offs)
            a2 += tl.load(P + s * MN + base + HALF + offs)
        # the reduce kernel stores the GEMM result in the output dtype; round the same way
        x1 = a1.to(Q.dtype.element_ty).to(tl.float32)
        x2 = a2.to(Q.dtype.element_ty).to(tl.float32)
    else:
        x1 = tl.load(P + base + offs).to(tl.float32)
        x2 = tl.load(P + base + HALF + offs).to(tl.float32)

    if h < NQ + NKV:
        pos = tl.load(POS + m)
        cos = tl.load(CS + pos * stride_cs + offs).to(tl.float32)
        sin = tl.load(CS + pos * stride_cs + HALF + offs).to(tl.float32)
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        if h < NQ:
            dst = Q + m.to(tl.int64) * (NQ * D) + h * D
        else:
            dst = K + m.to(tl.int64) * (NKV * D) + (h - NQ) * D
    else:
        o1 = x1
        o2 = x2
        dst = V + m.to(tl.int64) * (NKV * D) + (h - NQ - NKV) * D
    tl.store(dst + offs, o1.to(Q.dtype.element_ty))
    tl.store(dst + HALF + offs, o2.to(Q.dtype.element_ty))


def _flaggems_metax_mm():
    """FlagGems' MetaX mm module as loaded by flag_gems (same caches / compiled kernels)."""
    mod = sys.modules.get("_metax.ops.mm")
    if mod is None:
        import importlib

        mod = importlib.import_module("flag_gems.runtime.backend._metax.ops.mm")
    return mod


def fl_qkv_rope(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M, Kd = hidden.shape
    N = weight.shape[0]
    q = torch.empty((M, num_q_heads * head_dim), device=hidden.device, dtype=hidden.dtype)
    k = torch.empty((M, num_kv_heads * head_dim), device=hidden.device, dtype=hidden.dtype)
    v = torch.empty((M, num_kv_heads * head_dim), device=hidden.device, dtype=hidden.dtype)
    if M == 0:
        return q, k, v
    x = hidden if hidden.is_contiguous() else hidden.contiguous()
    wt = weight.t()

    gm = _flaggems_metax_mm()
    split_k = 1
    name = None
    if weight.is_contiguous():  # wt is then the stride-(1, K) view the NT table expects
        name = gm._select_mm_nt_config(x, wt, M, N, Kd)
    if name is not None:
        configs, _ = gm._load_mm_nt_table()
        split_k = int(configs[name].get("SPLIT_K", 1))
        if split_k > 1 and Kd % (split_k * configs[name]["BLOCK_K"]) != 0:
            split_k = 1

    if split_k > 1:
        kernel, block_m, block_n, _, _ = gm._mm_nt_fixed_kernel(name)
        partials = torch.empty((split_k, M, N), device=x.device, dtype=torch.float32)
        tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
        kernel[(tiles, split_k)](x, wt, partials, M, N, Kd, Kd // split_k)
        src, partial = partials, True
    else:
        src, partial = torch.mm(x, wt), False  # FlagGems mm (table / libtuner path)

    grid = (M, num_q_heads + 2 * num_kv_heads)
    _qkv_rope_epilogue_kernel[grid](
        src, M * N, positions, cos_sin_cache, q, k, v, N, cos_sin_cache.stride(0),
        NQ=num_q_heads, NKV=num_kv_heads, D=head_dim, SPLIT=split_k, PARTIAL=partial,
        num_warps=1,
    )
    return q, k, v


def fl_qkv_rope_fake(hidden, weight, positions, cos_sin_cache, num_q_heads, num_kv_heads, head_dim):
    M = hidden.shape[0]
    return (hidden.new_empty((M, num_q_heads * head_dim)),
            hidden.new_empty((M, num_kv_heads * head_dim)),
            hidden.new_empty((M, num_kv_heads * head_dim)))


_registered = False


def register_fused_decode_ops():
    global _registered
    if _registered:
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="fl_qkv_rope",
        op_func=fl_qkv_rope,
        mutates_args=[],
        fake_impl=fl_qkv_rope_fake,
    )
    _registered = True
