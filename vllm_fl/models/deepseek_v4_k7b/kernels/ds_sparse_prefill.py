# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Normalization shared by the TP-local attention variants."""

import torch
import triton
import triton.language as tl


@triton.jit
def sink_factor(max_log, sum_exp, sink):
    # The sink has zero value. Combine its denominator in the same shifted
    # domain as the accumulated PV; never exponentiate absolute logits.
    finite_sink = tl.where(sink == float("inf"), 0.0, sink)
    shift = tl.maximum(max_log, finite_sink)
    shift = tl.where(shift == float("-inf"), 0.0, shift)
    data_scale = tl.math.exp(max_log - shift)
    denominator = sum_exp * data_scale + tl.math.exp(finite_sink - shift)
    denominator = tl.where(denominator > 0.0, denominator, 1.0)
    return tl.where(
        (sum_exp > 0.0) & (sink != float("inf")),
        data_scale / denominator,
        0.0,
    )


"""Exact per-chunk softmax state materialization, then two PV-half CTAs.
Used after TP headpacking; probabilities retain the accepted BF16 rounding."""


@triton.jit
def qk_states(
    Q,
    KV,
    I,
    SINK,
    LENS,
    P,
    A,
    F,
    MAX,
    LSE,
    SQ,
    SKV,
    Q_ROW: tl.constexpr,
    TOPK: tl.constexpr,
    NC: tl.constexpr,
    SINK_ON: tl.constexpr,
    LEN_ON: tl.constexpr,
    SCALE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, 16)
    d = tl.arange(0, 256)
    k = tl.arange(0, 16)
    qp = Q + t * Q_ROW + h[:, None] * 512 + d[None, :]
    q0 = tl.load(qp, eviction_policy="evict_first")
    q1 = tl.load(qp + 256, eviction_policy="evict_first")
    max_log = tl.full([16], -float("inf"), tl.float32)
    sum_exp = tl.full([16], 0.0, tl.float32)
    topk_len = tl.minimum(tl.maximum(tl.load(LENS + t), 0), TOPK) if LEN_ON else TOPK
    for ck in range(tl.cdiv(topk_len, 16)):
        ki = ck * 16 + k
        ids = tl.load(I + t * TOPK + ki, ki < topk_len, other=-1)
        valid = (ids < SKV) & (ids >= 0)
        ids = tl.where(valid, ids, 0)
        kp = KV + d[:, None] + ids[None, :] * 512
        kv0 = tl.load(kp, cache_modifier=".cg")
        kv1 = tl.load(kp + 256, cache_modifier=".cg")
        qk = tl.dot(q0, kv0, out_dtype=tl.float32)
        qk = tl.dot(q1, kv1, qk, out_dtype=tl.float32)
        qk *= SCALE
        qk = tl.where(valid[None, :], qk, -float("inf"))
        new_max = tl.maximum(max_log, tl.max(qk, axis=1))
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        exp_qk = tl.math.exp(qk - safe_max[:, None])
        sum_qk = tl.sum(exp_qk, axis=1)
        alpha = tl.math.exp(max_log - safe_max)
        sum_exp = sum_exp * alpha + sum_qk
        tl.store(
            P + ((t * NC + ck) * 16 + h[:, None]) * 16 + k[None, :],
            exp_qk.to(tl.bfloat16),
        )
        tl.store(A + (t * NC + ck) * 16 + h, alpha)
        max_log = new_max
    valid_mask = max_log != -float("inf")
    max_log = tl.where(valid_mask, max_log, -float("inf"))
    orig_lse = max_log + tl.math.log(sum_exp)
    lse_out = tl.where(valid_mask, orig_lse, float("inf"))
    if SINK_ON:
        sink = tl.load(SINK + h)
        factor = sink_factor(max_log, sum_exp, sink)
    else:
        factor = 1.0 / tl.where(sum_exp > 0.0, sum_exp, 1.0)
    tl.store(F + t * 16 + h, factor)
    tl.store(MAX + t * 16 + h, max_log)
    tl.store(LSE + t * 16 + h, lse_out)


@triton.jit
def pv_replay(
    KV,
    I,
    LENS,
    P,
    A,
    F,
    MAX,
    OUT,
    SQ,
    SKV,
    OUT_ROW: tl.constexpr,
    TOPK: tl.constexpr,
    NC: tl.constexpr,
    LEN_ON: tl.constexpr,
    TRANS: tl.constexpr,
    BD: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    vs = tl.program_id(1) * BD
    h = tl.arange(0, 16)
    d = tl.arange(0, BD)
    k = tl.arange(0, 16)
    acc = tl.zeros([16, BD], tl.float32)
    topk_len = tl.minimum(tl.maximum(tl.load(LENS + t), 0), TOPK) if LEN_ON else TOPK
    for ck in range(tl.cdiv(topk_len, 16)):
        ki = ck * 16 + k
        ids = tl.load(I + t * TOPK + ki, ki < topk_len, other=-1)
        valid = (ids < SKV) & (ids >= 0)
        ids = tl.where(valid, ids, 0)
        vp = KV + (vs + d[:, None]) + ids[None, :] * 512
        v = tl.load(vp, valid[None, :], other=0.0, cache_modifier=".cg")
        p = tl.load(P + ((t * NC + ck) * 16 + h[:, None]) * 16 + k[None, :])
        a = tl.load(A + (t * NC + ck) * 16 + h)
        if TRANS:
            acc = tl.trans(
                tl.dot(v, tl.trans(p), tl.trans(acc * a[:, None]), out_dtype=tl.float32)
            )
        else:
            acc = tl.dot(p, v.trans(), acc * a[:, None], out_dtype=tl.float32)
    factor = tl.load(F + t * 16 + h)
    valid_out = tl.load(MAX + t * 16 + h) != -float("inf")
    out = tl.where(valid_out[:, None], acc * factor[:, None], 0.0)
    tl.store(
        OUT + t * OUT_ROW + h[:, None] * 512 + (vs + d[None, :]), out.to(tl.bfloat16)
    )


def buffers(q, topk):
    t = q.shape[0]
    nc = triton.cdiv(topk, 16)
    return (
        torch.empty((t, nc, 16, 16), device=q.device, dtype=torch.bfloat16),
        torch.empty((t, nc, 16), device=q.device, dtype=torch.float32),
        torch.empty((t, 16), device=q.device, dtype=torch.float32),
    )


def _prefill_real_heads(
    q, kv, indices, sm_scale, attn_sink, topk_length, out, real_heads
):
    # Only n_local_heads are consumed by the caller's output projection.
    assert real_heads == 16 and q.shape[1:] == (64, 512)
    assert q.dtype == kv.dtype == out.dtype == torch.bfloat16
    assert q.stride()[1:] == out.stride()[1:] == (512, 1)
    assert kv.shape[1:] == (1, 512) and kv.is_contiguous()
    assert indices.is_contiguous() and indices.shape[:2] == (q.shape[0], 1)
    assert indices.dtype == topk_length.dtype == torch.int32
    assert attn_sink.dtype == torch.float32
    t = q.shape[0]
    n = indices.shape[-1]
    nc = triton.cdiv(n, 16)
    p, a, f = buffers(q, n)
    maximum = torch.empty_like(f)
    lse = torch.empty_like(f)
    qk_states[(t,)](
        q,
        kv,
        indices,
        attn_sink,
        topk_length,
        p,
        a,
        f,
        maximum,
        lse,
        t,
        kv.shape[0],
        q.stride(0),
        n,
        nc,
        True,
        True,
        sm_scale,
        num_warps=2,
        num_stages=1,
    )
    # Only the T1024 prefill geometries checked against the original are tiled at 128.
    # The reduction order over the 16-key chunks and FP32 accumulator are unchanged.
    fast_pv = 1008 <= t <= 1024 and n in (128, 256, 1152)
    pv_replay[(t, 4 if fast_pv else 2)](
        kv,
        indices,
        topk_length,
        p,
        a,
        f,
        maximum,
        out,
        t,
        kv.shape[0],
        out.stride(0),
        n,
        nc,
        True,
        fast_pv,
        128 if fast_pv else 256,
        num_warps=1 if fast_pv else 2,
        num_stages=1,
    )
