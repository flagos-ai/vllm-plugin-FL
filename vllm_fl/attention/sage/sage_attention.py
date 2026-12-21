# Copyright (c) 2026 BAAI. All rights reserved.
# Adapted from SageAttention 1.0.6.
# SPDX-License-Identifier: BSD-3-Clause
#
# BSD 3-Clause License
#
# Copyright (c) 2024, Jintao Zhang, Haofeng Huang.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""Right-aligned causal Sage for packed queries and paged KV.

All modes use symmetric per-token, per-head INT8 QK, FP32 online softmax
and the original V dtype. No centering or scaling across future tokens.
"""

import torch
import triton
import triton.language as tl

from vllm.logger import init_logger

logger = init_logger("vllm." + __name__)

SAGE_MAX_WORKSPACE_BYTES = 256 << 20
MODES = ("paged", "stream")


@triton.jit
def _quantize(x):
    scale = tl.maximum(tl.max(tl.abs(x), axis=1) / 127.0, 1.0e-10)
    y = x / scale[:, None]
    return (y + tl.where(y >= 0, 0.5, -0.5)).to(tl.int8), scale


def _before_tuning(configs, named_args, **kwargs):
    # Triton calls this only for a new tuning key. Benchmarking synchronizes
    # the device, which is illegal inside a full graph capture.
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up this Sage shape before graph capture")
    return configs


def _bench(fn, quantiles):
    return triton.testing.do_bench(fn, warmup=3, rep=10, quantiles=quantiles)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": block}, num_warps=4, num_stages=1)
        for block in (16, 32, 64)
    ],
    key=["DEVICE", "PAGE", "HEADS", "DIM", "BATCH", "KV_BUCKET"],
    prune_configs_by={"early_config_prune": _before_tuning},
    do_bench=_bench,
)
@triton.jit
def _pack_keys(
    K,
    Packed,
    Scales,
    Table,
    Lengths,
    KSTR: tl.constexpr,
    TSTR: tl.constexpr,
    PAGE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    CAP,
    DEVICE,
    BATCH,
    KV_BUCKET,
    BLOCK: tl.constexpr,
):
    block, head, req = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    length = tl.load(Lengths + req)
    if block * BLOCK >= length:
        return
    pos = block * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, DIM)
    valid = pos < length
    page = tl.load(Table + req * TSTR[0] + pos // PAGE * TSTR[1], valid, 0).to(tl.int64)
    offset = page * KSTR[0] + pos % PAGE * KSTR[1] + head * KSTR[2]
    x = tl.load(K + offset[:, None] + d[None, :] * KSTR[3], valid[:, None], 0)
    row = (req * CAP + pos) * HEADS + head
    idx = row[:, None] * DIM + d[None, :]
    packed, scale = _quantize(x.to(tl.float32))
    tl.store(Packed + idx, packed, valid[:, None])
    tl.store(Scales + row, scale, valid)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": m, "BLOCK_N": n}, num_warps=4, num_stages=1)
        for m in (32, 64)
        for n in (32, 64)
    ],
    key=[
        "DEVICE",
        "PAGE",
        "HK",
        "GROUP",
        "DIM",
        "STREAM",
        "BATCH",
        "Q_BUCKET",
        "KV_BUCKET",
    ],
    prune_configs_by={"early_config_prune": _before_tuning},
    do_bench=_bench,
)
@triton.jit
def _forward(
    Q,
    K,
    Packed,
    Scales,
    V,
    Out,
    Table,
    Starts,
    Lengths,
    scale: tl.constexpr,
    QSTR: tl.constexpr,
    KSTR: tl.constexpr,
    VSTR: tl.constexpr,
    OSTR: tl.constexpr,
    TSTR: tl.constexpr,
    GROUP: tl.constexpr,
    PAGE: tl.constexpr,
    DIM: tl.constexpr,
    CAP,
    HK: tl.constexpr,
    STREAM: tl.constexpr,
    DEVICE,
    BATCH,
    Q_BUCKET,
    KV_BUCKET,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    block, head, request = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    start = tl.load(Starts + request)
    query_len = tl.load(Starts + request + 1) - start
    kv_len = tl.load(Lengths + request)
    row = block * BLOCK_M + tl.arange(0, BLOCK_M)
    channel = tl.arange(0, DIM)
    if block * BLOCK_M < query_len:
        query_ptr = (
            Q
            + (start + row[:, None]) * QSTR[0]
            + head * QSTR[1]
            + channel[None, :] * QSTR[2]
        )
        query = tl.load(
            query_ptr, (row[:, None] < query_len) & (channel[None, :] < DIM), 0
        )
        query_int, query_scale = _quantize(query.to(tl.float32) * scale)
        peak = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        denom = tl.full((BLOCK_M,), 0, tl.float32)
        accum = tl.full((BLOCK_M, DIM), 0, tl.float32)
        offset = kv_len - query_len
        stop = tl.minimum(kv_len, offset + (block + 1) * BLOCK_M)
        for lower in range(0, stop, BLOCK_N):
            pos = lower + tl.arange(0, BLOCK_N)
            page = tl.load(
                Table + request * TSTR[0] + pos // PAGE * TSTR[1], pos < kv_len, 0
            ).to(tl.int64)
            kv_head = head // GROUP
            key_offset = page * KSTR[0] + pos % PAGE * KSTR[1] + kv_head * KSTR[2]
            value_offset = page * VSTR[0] + pos % PAGE * VSTR[1] + kv_head * VSTR[2]
            valid = (pos[:, None] < kv_len) & (channel[None, :] < DIM)
            if STREAM:
                key = tl.load(
                    K + key_offset[:, None] + channel[None, :] * KSTR[3], valid, 0
                )
                key_int, key_scale = _quantize(key.to(tl.float32))
            else:
                krow = (request * CAP + pos) * HK + kv_head
                key_int = tl.load(
                    Packed + krow[:, None] * DIM + channel[None, :], valid, 0
                )
                key_scale = tl.load(Scales + krow, pos < kv_len, 0.0)
            scores = tl.dot(query_int, tl.trans(key_int)).to(tl.float32) * (
                query_scale[:, None] * key_scale[None, :]
            )
            scores = tl.where(
                (pos[None, :] < kv_len) & (pos[None, :] <= row[:, None] + offset),
                scores,
                -float("inf"),
            )
            next_peak = tl.maximum(peak, tl.max(scores, 1))
            probs = tl.math.exp2(scores - next_peak[:, None])
            weight = tl.math.exp2(peak - next_peak)
            denom = denom * weight + tl.sum(probs, 1)
            value = tl.load(
                V + value_offset[:, None] + channel[None, :] * VSTR[3], valid, 0
            )
            accum = tl.dot(probs.to(value.dtype), value, accum * weight[:, None])
            peak = next_peak
        out_ptr = (
            Out
            + (start + row[:, None]) * OSTR[0]
            + head * OSTR[1]
            + channel[None, :] * OSTR[2]
        )
        tl.store(
            out_ptr,
            accum / denom[:, None],
            (row[:, None] < query_len) & (channel[None, :] < DIM),
        )


def supported(
    q, k, v, out, block_table, cu_seqlens_q, seqused_k, max_seqlen_q, max_seqlen_k, mode
):
    batch = seqused_k.numel()
    return (
        mode in MODES
        and q.is_cuda
        and q.ndim == 3
        and q.shape == out.shape
        and q.dtype in (torch.float16, torch.bfloat16)
        and k.ndim == 4
        and k.shape == v.shape
        and k.size(1) > 0
        and q.size(2) == k.size(3)
        and q.size(2) in (64, 128, 256)
        and k.size(2) > 0
        and q.size(1) > 0
        and q.size(1) % k.size(2) == 0
        and all(t.device == q.device and t.dtype == q.dtype for t in (k, v, out))
        and 0 < max_seqlen_q <= max_seqlen_k
        and 0 < batch <= 65535
        and cu_seqlens_q.shape == (batch + 1,)
        and seqused_k.ndim == 1
        and cu_seqlens_q.is_contiguous()
        and seqused_k.is_contiguous()
        and block_table.ndim == 2
        and block_table.size(0) >= batch
        and block_table.size(1) * k.size(1) >= max_seqlen_k
        and all(
            t.device == q.device and t.dtype in (torch.int32, torch.int64)
            for t in (block_table, cu_seqlens_q, seqused_k)
        )
        and (
            mode != "paged"
            or batch * max_seqlen_k * k.size(2) * (q.size(2) + 4)
            <= SAGE_MAX_WORKSPACE_BYTES
        )
    )


def sage_attention(
    q,
    k,
    v,
    out,
    block_table,
    cu_seqlens_q,
    seqused_k,
    max_seqlen_q,
    max_seqlen_k,
    softmax_scale,
    *,
    mode="auto",
    workspace=None,
):
    """Write caller-owned output. Page IDs and actual lengths follow vLLM metadata."""
    if mode == "auto":
        return graph_attention(
            q,
            k,
            v,
            out,
            block_table,
            cu_seqlens_q,
            seqused_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale,
            mode=mode,
            workspace=workspace,
        )
    if not supported(
        q,
        k,
        v,
        out,
        block_table,
        cu_seqlens_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        mode,
    ):
        raise ValueError("Unsupported paged Sage attention inputs")
    batch = seqused_k.numel()
    heads, dim = q.shape[1:]
    page, hk = k.shape[1:3]
    stream = mode == "stream"
    cap = max_seqlen_k
    packed = scales = None
    if not stream and workspace is not None:
        packed, scales = workspace
        size = batch * cap
        if (
            packed.dtype != torch.int8
            or scales.dtype != torch.float32
            or packed.device != k.device
            or scales.device != k.device
            or not packed.is_contiguous()
            or not scales.is_contiguous()
            or packed.shape[1:] != (hk, dim)
            or scales.shape[1:] != (hk,)
            or min(packed.size(0), scales.size(0)) < size
        ):
            raise ValueError("Incompatible Sage workspace")
        packed = packed[:size].view(batch, cap, hk, dim)
        scales = scales[:size].view(batch, cap, hk)
    elif not stream:
        packed = k.new_empty((batch, cap, hk, dim), dtype=torch.int8)
        scales = k.new_empty((batch, cap, hk), dtype=torch.float32)
    # Bucket the host bounds only. Actual row lengths stay on device.
    q_bucket = triton.next_power_of_2(max_seqlen_q)
    kv_bucket = triton.next_power_of_2(max_seqlen_k)
    if not stream:
        _pack_keys[lambda meta: (triton.cdiv(max_seqlen_k, meta["BLOCK"]), hk, batch)](
            k,
            packed,
            scales,
            block_table,
            seqused_k,
            k.stride(),
            block_table.stride(),
            page,
            hk,
            dim,
            cap,
            q.device.index,
            batch,
            kv_bucket,
        )
    _forward[lambda meta: (triton.cdiv(max_seqlen_q, meta["BLOCK_M"]), heads, batch)](
        q,
        k,
        packed,
        scales,
        v,
        out,
        block_table,
        cu_seqlens_q,
        seqused_k,
        softmax_scale * 1.4426950408889634,
        q.stride(),
        k.stride(),
        v.stride(),
        out.stride(),
        block_table.stride(),
        heads // hk,
        page,
        dim,
        cap,
        hk,
        stream,
        q.device.index,
        batch,
        q_bucket,
        kv_bucket,
    )
    return out


def graph_attention(
    q,
    k,
    v,
    out,
    block_table,
    starts,
    lengths,
    max_query,
    max_kv,
    scale,
    *,
    mode="auto",
    workspace=None,
):
    """Bound scratch at capture time using fixed groups of packed requests.

    Query offsets remain relative to the original Q and output buffers.
    """
    rows = lengths.numel()
    if rows == 0 or max_kv <= 0:
        raise ValueError("Sage requires non-empty attention metadata")
    if mode == "auto":
        mode = "paged"
    if mode == "paged":
        capacity = SAGE_MAX_WORKSPACE_BYTES // (k.size(2) * (q.size(2) + 4))
        if workspace is not None:
            capacity = min(capacity, workspace[0].size(0), workspace[1].size(0))
        if capacity < max_kv:
            logger.info_once(
                "SageAttention v1 using stream quantization: prepack workspace too small",
                scope="local",
            )
            mode = "stream"
        else:
            rows = min(rows, capacity // max_kv)
    for start in range(0, lengths.numel(), rows):
        stop = min(start + rows, lengths.numel())
        sage_attention(
            q,
            k,
            v,
            out,
            block_table[start:stop],
            starts[start : stop + 1],
            lengths[start:stop],
            max_query,
            max_kv,
            scale,
            mode=mode,
            workspace=workspace,
        )
    return out
