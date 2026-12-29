# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""FlagTree kernels for the MetaX DSv4 INT8 sparse indexer's two logits calls (v2 direct CompiledKernel.run)."""

from importlib import import_module

import torch
import triton
import triton.language as tl
from ds_triton_fast import FastTritonKernel


@triton.jit
def dsv4_int8_prefill_scores(
    Q,
    K,
    Scales,
    Weights,
    Starts,
    Ends,
    Out,
    q_row,
    q_head,
    q_dim,
    k_row,
    k_dim,
    scale_stride,
    w_row,
    w_head,
    start_stride,
    end_stride,
    columns,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BH: tl.constexpr,
    BD: tl.constexpr,
    BN: tl.constexpr,
    CLEAN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    start = tl.load(Starts + row * start_stride)
    end = tl.load(Ends + row * end_stride)
    valid = (col >= start) & (col < end) & (col < columns)
    destination = Out + row * columns + col
    if tl.program_id(1) * BN < end and (tl.program_id(1) + 1) * BN > start:
        d = tl.arange(0, BD)
        h = tl.arange(0, BH)
        q = tl.load(
            Q + row * q_row + h[:, None] * q_head + d[None, :] * q_dim,
            (h[:, None] < HEADS) & (d[None, :] < DIM),
            other=0,
        )
        key = tl.load(
            K + col[:, None].to(tl.int64) * k_row + d[None, :] * k_dim,
            valid[:, None] & (d[None, :] < DIM),
            other=0,
        )
        scale = tl.load(Scales + col * scale_stride, valid, other=0).to(tl.float32)
        weight = tl.load(Weights + row * w_row + h * w_head, h < HEADS, other=0).to(
            tl.float32
        )
        scores = tl.dot(q, tl.trans(key), out_dtype=tl.int32).to(tl.float32)
        logits = tl.sum(tl.maximum(scores, 0.0) * weight[:, None], axis=0) * scale
        if CLEAN:
            tl.store(destination, tl.where(valid, logits, -float("inf")), col < columns)
        else:
            tl.store(destination, logits, valid)
    elif CLEAN:
        tl.store(destination, -float("inf"), col < columns)


_PREFILL_L = FastTritonKernel(dsv4_int8_prefill_scores, num_warps=4)
_DECODE_FN = None


def prefill(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, clean_logits=True):
    keys, scales = kv
    rows, heads, dim = q.shape
    columns = keys.shape[0]
    if q.dtype != torch.int8 or keys.dtype != torch.int8 or keys.shape[1] != dim:
        raise ValueError("Expected INT8 DSv4 Q/K with matching head dimensions")
    if weights.shape != (rows, heads) or scales.numel() != columns:
        raise ValueError("Inconsistent DSv4 head weights or key scales")
    output = q.new_empty((rows, columns), dtype=torch.float32)
    if rows and columns:
        scales = scales.reshape(columns)
        qr, qh, qd = q.stride()
        kr, kd = keys.stride()
        ss = scales.stride(0)
        wr, wh = weights.stride()
        ks_st = cu_seqlen_ks.stride(0)
        ke_st = cu_seqlen_ke.stride(0)
        bh = max(16, triton.next_power_of_2(heads))
        bd = max(32, triton.next_power_of_2(dim))
        dev_idx = q.device.index
        gy = (columns + 127) // 128
        key = (
            dev_idx,
            scales.dtype,
            weights.dtype,
            cu_seqlen_ks.dtype,
            cu_seqlen_ke.dtype,
            (q.data_ptr() & 15) == 0,
            (keys.data_ptr() & 15) == 0,
            (scales.data_ptr() & 15) == 0,
            (weights.data_ptr() & 15) == 0,
            (cu_seqlen_ks.data_ptr() & 15) == 0,
            (cu_seqlen_ke.data_ptr() & 15) == 0,
            (output.data_ptr() & 15) == 0,
            qr == 1,
            (qr & 15) == 0,
            qh == 1,
            (qh & 15) == 0,
            qd == 1,
            (qd & 15) == 0,
            kr == 1,
            (kr & 15) == 0,
            kd == 1,
            (kd & 15) == 0,
            ss == 1,
            (ss & 15) == 0,
            wr == 1,
            (wr & 15) == 0,
            wh == 1,
            (wh & 15) == 0,
            ks_st == 1,
            (ks_st & 15) == 0,
            ke_st == 1,
            (ke_st & 15) == 0,
            columns == 1,
            (columns & 15) == 0,
            heads,
            dim,
            bh,
            bd,
            128,
            clean_logits,
        )
        _PREFILL_L.launch(
            dev_idx,
            rows,
            gy,
            1,
            key,
            q,
            keys,
            scales,
            weights,
            cu_seqlen_ks,
            cu_seqlen_ke,
            output,
            qr,
            qh,
            qd,
            kr,
            kd,
            ss,
            wr,
            wh,
            ks_st,
            ke_st,
            columns,
            heads,
            dim,
            bh,
            bd,
            128,
            clean_logits,
        )
    return output


def decode(
    q,
    kv_cache,
    weights,
    context_lens,
    block_tables,
    schedule_metadata,
    max_model_len,
    clean_logits=True,
):
    global _DECODE_FN
    if _DECODE_FN is None:
        from vllm_metax.utils.deep_gemm import _int8_paged_mqa_logits_strided

        _DECODE_FN = _int8_paged_mqa_logits_strided
    return _DECODE_FN(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
        clean_logits,
    )


def install():
    layer = import_module(
        "vllm_metax.registry.custom_ops.layers.sparse_attn_indexer.int8"
    )
    layer.int8_mqa_logits = prefill
    layer.int8_paged_mqa_logits = decode
