# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Use FlagGems-vLLM for the standalone MetaX mHC post write on DSv4 (v2 direct CompiledKernel.run + num_warps=2)."""

import ast
import inspect
from importlib import import_module

import torch
from ds_triton_fast import FastTritonKernel

_MHC_POST_MOD = None
_HC4_LAUNCHER = None
_GEN_LAUNCHER = None
_BF16 = torch.bfloat16
_FP32 = torch.float32


def _ensure_loaded():
    global _MHC_POST_MOD, _HC4_LAUNCHER, _GEN_LAUNCHER
    if _MHC_POST_MOD is None:
        _MHC_POST_MOD = import_module("flaggems_vllm.ops.mhc.mhc_post")
        _HC4_LAUNCHER = FastTritonKernel(
            _MHC_POST_MOD.mhc_post_kernel_hc_mult_4.fn, num_warps=2, num_stages=1
        )
        _GEN_LAUNCHER = FastTritonKernel(
            _MHC_POST_MOD.mhc_post_kernel_generic.fn, num_warps=4, num_stages=1
        )


def write_post(a, b, c, d, x, hc, hidden, n_thr=128, h_blk=1024):
    """Native low-level ABI: x receives c[o]*d + sum_i(a[i,o]*b[i])."""
    n = b.shape[0]
    if b.shape != (n, hc, hidden) or a.shape != (n, hc, hc) or c.shape != (n, hc):
        raise ValueError("mHC post: inconsistent mixing or residual shape")
    if d.shape != (n, hidden) or x.shape != b.shape:
        raise ValueError("mHC post: inconsistent layer input or destination")
    if b.dtype != _BF16 or d.dtype != _BF16 or x.dtype != _BF16:
        raise TypeError("DSv4 mHC residual, layer output and destination must be BF16")
    if a.dtype != _FP32 or c.dtype != _FP32:
        raise TypeError("DSv4 mHC mixing coefficients must use FP32")
    if not x.numel():
        return
    if _MHC_POST_MOD is None:
        _ensure_loaded()
    out = (
        x if x.is_contiguous() else torch.empty(x.shape, device=x.device, dtype=x.dtype)
    )
    bc = b if b.is_contiguous() else b.contiguous()
    cc = c if c.is_contiguous() else c.contiguous()
    dc = d if d.is_contiguous() else d.contiguous()
    block = 1024
    as0, as1, as2 = a.stride()
    dev_idx = x.device.index
    gy = (hidden + block - 1) // block
    if hc == 4:
        key = (
            dev_idx,
            hidden,
            block,
            (a.data_ptr() & 15) == 0,
            (bc.data_ptr() & 15) == 0,
            (cc.data_ptr() & 15) == 0,
            (dc.data_ptr() & 15) == 0,
            (out.data_ptr() & 15) == 0,
            as0 == 1,
            (as0 & 15) == 0,
            as1 == 1,
            (as1 & 15) == 0,
            as2 == 1,
            (as2 & 15) == 0,
        )
        _HC4_LAUNCHER.launch(
            dev_idx, n, gy, 1, key, a, bc, cc, dc, out, as0, as1, as2, hidden, block
        )
    else:
        key = (
            dev_idx,
            hidden,
            hc,
            block,
            (a.data_ptr() & 15) == 0,
            (bc.data_ptr() & 15) == 0,
            (cc.data_ptr() & 15) == 0,
            (dc.data_ptr() & 15) == 0,
            (out.data_ptr() & 15) == 0,
            as0 == 1,
            (as0 & 15) == 0,
            as1 == 1,
            (as1 & 15) == 0,
            as2 == 1,
            (as2 & 15) == 0,
        )
        _GEN_LAUNCHER.launch(
            dev_idx,
            n,
            hc,
            gy,
            key,
            a,
            bc,
            cc,
            dc,
            out,
            as0,
            as1,
            as2,
            hidden,
            hc,
            block,
        )
    if out is not x:
        x.copy_(out)


def install():
    _ensure_loaded()
    module = import_module("vllm_metax.model_executor.kernels.mhc.tilelang_kernels")
    native = module.mhc_post_tilelang
    if native is write_post:
        return
    expected = ("a", "b", "c", "d", "x", "hc", "hidden", "n_thr", "h_blk")
    definitions = [
        node
        for node in ast.parse(inspect.getsource(module)).body
        if isinstance(node, ast.FunctionDef) and node.name == "mhc_post_tilelang"
    ]
    if (
        len(definitions) != 1
        or tuple(arg.arg for arg in definitions[0].args.args) != expected
    ):
        raise ValueError("Native mHC post ABI differs from the pinned MetaX worker")
    module.mhc_post_tilelang = write_post
