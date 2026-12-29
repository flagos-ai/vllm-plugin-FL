# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Bind FlagGems-vLLM kernels at the V16/V19 call sites, retaining graph buffers (v2 direct CompiledKernel.run)."""

import importlib

import torch
from ds_triton_fast import FastTritonKernel
from triton.runtime.jit import JITFunction


def bind_indices():
    ops = "flaggems_vllm.ops.deepseek_v4_attention_"
    combine_module = importlib.import_module(ops + "combine_topk_swa_indices")
    global_module = importlib.import_module(
        ops + "compute_global_topk_indices_and_lens"
    )
    combine_kernel = combine_module._combine_topk_swa_indices_kernel
    while not isinstance(combine_kernel, JITFunction):
        combine_kernel = combine_kernel.fn
    global_kernel = global_module._compute_global_topk_indices_and_lens_kernel
    while not isinstance(global_kernel, JITFunction):
        global_kernel = global_kernel.fn

    combine_l = FastTritonKernel(combine_kernel, num_warps=4)
    power = combine_module._next_power_of_2_or_1

    from guarded_global_indices import compute_global_topk_indices_and_lens as compute

    def combine(
        topk_indices,
        query_start_loc,
        seq_lens,
        gather_lens,
        window_size,
        compress_ratio,
        topk,
        M,
        N,
        out=None,
    ):
        rows, width = topk_indices.shape
        columns = ((topk + window_size + 127) // 128) * 128
        if out is None:
            out = (
                topk_indices.new_empty((rows, columns), dtype=torch.int32),
                topk_indices.new_empty((rows,), dtype=torch.int32),
            )
        indices, lens = out
        if indices.shape != (rows, columns) or lens.shape != (rows,):
            raise ValueError("Unexpected DSv4 combined index output shape")
        if rows and seq_lens.numel():
            is0 = indices.stride(0)
            ts0 = topk_indices.stride(0)
            pw = power(width)
            pws = power(window_size)
            pc = power(columns)
            dev_idx = topk_indices.device.index
            key = (
                dev_idx,
                indices.dtype,
                lens.dtype,
                topk_indices.dtype,
                query_start_loc.dtype,
                seq_lens.dtype,
                gather_lens.dtype,
                (indices.data_ptr() & 15) == 0,
                (lens.data_ptr() & 15) == 0,
                (topk_indices.data_ptr() & 15) == 0,
                (query_start_loc.data_ptr() & 15) == 0,
                (seq_lens.data_ptr() & 15) == 0,
                (gather_lens.data_ptr() & 15) == 0,
                is0 == 1,
                (is0 & 15) == 0,
                ts0 == 1,
                (ts0 & 15) == 0,
                M == 1,
                (M & 15) == 0,
                N == 1,
                (N & 15) == 0,
                topk,
                compress_ratio,
                window_size,
                pw,
                pws,
                columns,
                pc,
            )
            combine_l.launch(
                dev_idx,
                seq_lens.shape[0],
                128,
                1,
                key,
                indices,
                is0,
                lens,
                topk_indices,
                ts0,
                query_start_loc,
                seq_lens,
                gather_lens,
                M,
                N,
                topk,
                compress_ratio,
                window_size,
                pw,
                pws,
                columns,
                pc,
            )
        return indices, lens

    return compute, combine


def install():
    cache = importlib.import_module("vllm.models.deepseek_v4.common.ops.cache_utils")
    exports = importlib.import_module("vllm.models.deepseek_v4.common.ops")
    flash = importlib.import_module("vllm_metax.models.deepseek_v4.metax.flashmla")
    attention = importlib.import_module("vllm_metax.models.deepseek_v4.attention")
    norm = importlib.import_module(
        "flaggems_vllm.ops.deepseek_v4_attention_fused_q_kv_rmsnorm"
    )
    compute, combine = bind_indices()
    for owner in (cache, exports, flash):
        owner.compute_global_topk_indices_and_lens = compute
        owner.combine_topk_swa_indices = combine
    attention.fused_q_kv_rmsnorm = norm.fused_q_kv_rmsnorm
