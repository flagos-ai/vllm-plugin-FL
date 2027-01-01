# SPDX-License-Identifier: Apache-2.0
"""Split-K decode, using 32 keys for one row and 64 for wider batches."""

import torch
import triton
import triton.language as tl


@triton.jit
def _hy4_decode_partial(
    q,
    kv,
    ids,
    length,
    partial,
    stats,
    cache_rows,
    SCALE: tl.constexpr,
    BK: tl.constexpr,
    WITH_LENGTH: tl.constexpr,
):
    row = tl.program_id(1)
    part = tl.program_id(0)
    heads = tl.arange(0, 16)
    cols = tl.arange(0, 256)
    rope = tl.arange(0, 64)
    tokens = part * BK + tl.arange(0, BK)
    limit = tl.load(length + row) if WITH_LENGTH else 2048
    slot = tl.load(ids + row * 2048 + tokens, tokens < limit, other=-1)
    valid = (slot >= 0) & (slot < cache_rows)
    slot = tl.where(valid, slot, 0).to(tl.int64)
    kbase = kv + slot[None, :] * 576
    k0 = tl.load(kbase + cols[:, None], valid[None, :], other=0)
    k1 = tl.load(kbase + 256 + cols[:, None], valid[None, :], other=0)
    kr = tl.load(kbase + 512 + rope[:, None], valid[None, :], other=0)
    qbase = q + row * 8 * 576 + heads[:, None] * 576
    q0 = tl.load(qbase + cols[None, :], heads[:, None] < 8, other=0)
    q1 = tl.load(qbase + 256 + cols[None, :], heads[:, None] < 8, other=0)
    qr = tl.load(qbase + 512 + rope[None, :], heads[:, None] < 8, other=0)
    scores = tl.dot(q0, k0)
    scores = tl.dot(q1, k1, scores)
    scores = tl.where(valid[None, :], tl.dot(qr, kr, scores) * SCALE, -float("inf"))
    maximum = tl.max(scores, 1)
    exp = tl.exp(scores - tl.where(maximum == -float("inf"), 0.0, maximum)[:, None])
    denom = tl.sum(exp, 1)
    base = (row * (2048 // BK) + part) * 8 + heads
    tl.store(stats + 2 * base, maximum, heads < 8)
    tl.store(stats + 2 * base + 1, denom, heads < 8)
    outbase = partial + base[:, None] * 512
    weights = exp.to(tl.bfloat16)
    tl.store(outbase + cols[None, :], tl.dot(weights, tl.trans(k0)), heads[:, None] < 8)
    tl.store(
        outbase + 256 + cols[None, :], tl.dot(weights, tl.trans(k1)), heads[:, None] < 8
    )


@triton.jit
def _hy4_decode_merge(
    partial,
    stats,
    sinks,
    lengths,
    output,
    maximum,
    lse,
    PARTS: tl.constexpr,
    WITH_SINK: tl.constexpr,
    WITH_LENGTH: tl.constexpr,
    WIDTH: tl.constexpr,
):
    col = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
    head = tl.program_id(1)
    row = tl.program_id(2)
    p = tl.arange(0, PARTS)
    offset = (row * PARTS + p) * 8 + head
    maxima = tl.load(stats + offset * 2)
    sums = tl.load(stats + offset * 2 + 1)
    high = tl.max(maxima, 0)
    active = high != -float("inf")
    key_anchor = tl.where(active, high, 0.0)
    coeff = tl.exp(maxima - key_anchor)
    key_sum = tl.sum(coeff * sums, 0)
    value = tl.load(partial + offset[:, None] * 512 + col[None, :])
    numerator = tl.sum(value * coeff[:, None], 0)
    sink = tl.load(sinks + head) if WITH_SINK else -float("inf")
    anchor = tl.maximum(key_anchor, sink)
    key_factor = tl.exp(key_anchor - anchor)
    denominator = key_sum * key_factor + tl.exp(sink - anchor)
    result = tl.where(
        active & (sink != float("inf")), numerator * key_factor / denominator, 0.0
    )
    idx = row * 8 + head
    tl.store(output + idx * 512 + col, result.to(tl.bfloat16))
    if tl.program_id(0) == 0:
        # The frozen vendor decode wrapper exposes maxima in base-two units.
        no_tile = (tl.load(lengths + row) == 0) if WITH_LENGTH else False
        tl.store(maximum + idx, tl.where(no_tile, 0.0, high * 1.4426950408889634))
        tl.store(lse + idx, tl.where(active, high + tl.log(key_sum), float("inf")))


def split_decode(
    q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None, *, key_tile=32
):
    rows = q.size(0)
    if not (
        0 < rows <= 64
        and q.shape == (rows, 8, 576)
        and kv.ndim == 3
        and kv.shape[1:] == (1, 576)
        and indices.shape == (rows, 1, 2048)
        and q.dtype == kv.dtype == torch.bfloat16
        and indices.dtype == torch.int32
        and d_v == 512
        and sm_scale == 0.0625
        and key_tile in (16, 32)
    ):
        raise ValueError("Unsupported HY4 split-decode tensor contract")
    if (
        attn_sink is not None
        and (attn_sink.shape != (8,) or attn_sink.dtype != torch.float32)
        or topk_length is not None
        and (topk_length.shape != (rows,) or topk_length.dtype != torch.int32)
        or any(
            t is not None and (not t.is_contiguous() or t.device != q.device)
            for t in (q, kv, indices, topk_length, attn_sink)
        )
    ):
        raise ValueError("Unsupported HY4 split-decode layout, sink, length or device")
    parts = 2048 // key_tile
    partial = torch.empty((rows, parts, 8, 512), device=q.device, dtype=torch.float32)
    stats = torch.empty((rows, parts, 8, 2), device=q.device, dtype=torch.float32)
    out = q.new_empty((rows, 8, 512))
    mx = torch.empty((rows, 8), device=q.device, dtype=torch.float32)
    lse = torch.empty_like(mx)
    _hy4_decode_partial[(parts, rows)](
        q,
        kv,
        indices,
        topk_length,
        partial,
        stats,
        kv.shape[0],
        sm_scale,
        key_tile,
        topk_length is not None,
        num_warps=2,
        num_stages=1,
    )
    _hy4_decode_merge[(8, 8, rows)](
        partial,
        stats,
        attn_sink,
        topk_length,
        out,
        mx,
        lse,
        parts,
        attn_sink is not None,
        topk_length is not None,
        64,
        num_warps=4,
        num_stages=1,
    )
    return out, mx, lse


@triton.jit
def hy4_hq8_chunked_partial(
    Q,
    KV,
    Ids,
    Length,
    Partial,
    Stats,
    cache_rows,
    SCALE: tl.constexpr,
    KEYS: tl.constexpr,
    FEATURE: tl.constexpr,
    WITH_LENGTH: tl.constexpr,
):
    row = tl.program_id(1)
    part = tl.program_id(0)
    head = tl.arange(0, 16)
    token = part * KEYS + tl.arange(0, KEYS)
    limit = tl.load(Length + row) if WITH_LENGTH else 2048
    slot = tl.load(Ids + row * 2048 + token, token < limit, -1)
    valid = (slot >= 0) & (slot < cache_rows)
    idx = (row * (2048 // KEYS) + part) * 8 + head
    if tl.sum(valid.to(tl.int32), 0) > 0:
        safe = tl.where(valid, slot, 0).to(tl.int64)
        feature = tl.arange(0, FEATURE)
        query = Q + row * 8 * 576 + head * 576
        keys = KV + safe * 576
        score = tl.zeros((16, KEYS), dtype=tl.float32)
        # Each iteration reuses the same shared tiles for K and Q.
        for chunk in range(tl.cdiv(576, FEATURE)):
            col = chunk * FEATURE + feature
            q = tl.load(
                query[:, None] + col[None, :],
                (head[:, None] < 8) & (col[None, :] < 576),
                0,
            )
            k = tl.load(
                keys[None, :] + col[:, None], valid[None, :] & (col[:, None] < 576), 0
            )
            score = tl.dot(q, k, score)
        score = tl.where(valid[None, :], score * SCALE, -float("inf"))
        maximum = tl.max(score, 1)
        exp = tl.exp(score - tl.where(maximum == -float("inf"), 0.0, maximum)[:, None])
        denom = tl.sum(exp, 1)
        tl.store(Stats + idx * 2, maximum, head < 8)
        tl.store(Stats + idx * 2 + 1, denom, head < 8)
        weights = exp.to(tl.bfloat16)
        for chunk in range(512 // FEATURE):
            col = chunk * FEATURE + feature
            v = tl.load(keys[:, None] + col[None, :], valid[:, None], 0)
            tl.store(
                Partial + idx[:, None] * 512 + col[None, :],
                tl.dot(weights, v),
                head[:, None] < 8,
            )
    else:
        tl.store(Stats + idx * 2, -float("inf"), head < 8)
        tl.store(Stats + idx * 2 + 1, 0.0, head < 8)


@triton.jit
def hy4_hq8_tile_merge(
    Partial,
    Stats,
    Sink,
    Length,
    Out,
    Maximum,
    Lse,
    PARTS: tl.constexpr,
    WITH_SINK: tl.constexpr,
    WITH_LENGTH: tl.constexpr,
    WIDTH: tl.constexpr,
):
    col = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
    head = tl.program_id(1)
    row = tl.program_id(2)
    part = tl.arange(0, PARTS)
    offset = (row * PARTS + part) * 8 + head
    maxima, sums = tl.load(Stats + offset * 2), tl.load(Stats + offset * 2 + 1)
    high = tl.max(maxima, 0)
    active = high != -float("inf")
    anchor = tl.where(active, high, 0.0)
    coeff = tl.exp(maxima - anchor)
    denom = tl.sum(coeff * sums, 0)
    value = tl.load(
        Partial + offset[:, None] * 512 + col[None, :], sums[:, None] > 0, 0
    )
    numerator = tl.sum(value.to(tl.float32) * coeff[:, None], 0)
    sink = tl.load(Sink + head) if WITH_SINK else -float("inf")
    with_sink = tl.maximum(anchor, sink)
    key_factor = tl.exp(anchor - with_sink)
    normalizer = denom * key_factor + tl.exp(sink - with_sink)
    result = tl.where(
        active & (sink != float("inf")), numerator * key_factor / normalizer, 0.0
    )
    index = row * 8 + head
    tl.store(Out + index * 512 + col, result.to(tl.bfloat16))
    if tl.program_id(0) == 0:
        no_keys = tl.load(Length + row) == 0 if WITH_LENGTH else False
        tl.store(Maximum + index, tl.where(no_keys, 0.0, high * 1.4426950408889634))
        tl.store(Lse + index, tl.where(active, high + tl.log(denom), float("inf")))


def supports(q, kv, indices, sm_scale, d_v, attn_sink, topk_length):
    rows = q.shape[0]
    return (
        0 < rows <= 64
        and q.shape == (rows, 8, 576)
        and kv.ndim == 3
        and kv.shape[1:] == (1, 576)
        and indices.shape == (rows, 1, 2048)
        and q.dtype == kv.dtype == torch.bfloat16
        and indices.dtype == torch.int32
        and d_v == 512
        and sm_scale == 0.0625
        and (
            attn_sink is None
            or (attn_sink.shape == (8,) and attn_sink.dtype == torch.float32)
        )
        and (
            topk_length is None
            or (topk_length.shape == (rows,) and topk_length.dtype == torch.int32)
        )
        and all(
            t is None or (t.device == q.device and t.is_contiguous())
            for t in (q, kv, indices, attn_sink, topk_length)
        )
    )


def try_decode(q, kv, indices, sm_scale, sink, lengths):
    if not q.is_cuda or not supports(q, kv, indices, sm_scale, 512, sink, lengths):
        return None
    rows = q.shape[0]
    if rows == 1:
        return split_decode(q, kv, indices, sm_scale, 512, sink, lengths)[0]
    partial = torch.empty((rows, 32, 8, 512), dtype=torch.float32, device=q.device)
    stats = torch.empty((rows, 32, 8, 2), dtype=torch.float32, device=q.device)
    out = q.new_empty((rows, 8, 512))
    maximum = stats.new_empty((rows, 8))
    lse = torch.empty_like(maximum)
    hy4_hq8_chunked_partial[(32, rows)](
        q,
        kv,
        indices,
        lengths,
        partial,
        stats,
        kv.shape[0],
        sm_scale,
        64,
        128,
        lengths is not None,
        num_warps=4,
        num_stages=1,
    )
    hy4_hq8_tile_merge[(4, 8, rows)](
        partial,
        stats,
        sink,
        lengths,
        out,
        maximum,
        lse,
        32,
        sink is not None,
        lengths is not None,
        128,
        num_warps=4,
        num_stages=1,
    )
    return out
