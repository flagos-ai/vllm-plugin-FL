# SPDX-License-Identifier: Apache-2.0
"""Paged decode attention for Iluvatar (query_len == 1, GQA).

vLLM's unified attention kernel tiles queries as BLOCK_M = 16 rows per program; for
decode with 8 query heads per KV head half of those rows are padding, and each KV tile
is only 16 tokens, so on BI-V150 it reaches ~27% of the measured copy bandwidth.

Here one program handles (sequence, kv head, segment): it loads the G = num_q_heads /
num_kv_heads query heads once, streams the segment's K/V tiles (TILE tokens gathered
through the block table) and keeps an online softmax per query head. Segments are
combined by a small reduce kernel (flash-decoding).
"""

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _decode_attn_kernel(
    Q, K, V, BT, SEQ, O, PO, PM, PL,
    scale,
    stride_qt, stride_qh,
    stride_kb, stride_kt, stride_kh,
    stride_vb, stride_vt, stride_vh,
    stride_bt,
    stride_ot, stride_oh,
    G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BS: tl.constexpr,
    TILE: tl.constexpr, NSEG: tl.constexpr, USE_DOT: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.program_id(2)
    seq_len = tl.load(SEQ + b)
    tiles = tl.cdiv(seq_len, TILE)
    tiles_per_seg = tl.cdiv(tiles, NSEG)
    t_lo = s * tiles_per_seg
    t_hi = tl.minimum(t_lo + tiles_per_seg, tiles)

    offs_g = tl.arange(0, GP)
    offs_d = tl.arange(0, D)
    offs_t = tl.arange(0, TILE)
    gmask = offs_g < G
    q = tl.load(Q + b * stride_qt + (h * G + offs_g)[:, None] * stride_qh + offs_d[None, :],
                mask=gmask[:, None], other=0.0)
    q = (q.to(tl.float32) * (scale * 1.4426950408889634))  # exp2 domain

    m_i = tl.full((GP,), float("-inf"), tl.float32)
    l_i = tl.zeros((GP,), tl.float32)
    acc = tl.zeros((GP, D), tl.float32)
    for t in range(t_lo, t_hi):
        tok = t * TILE + offs_t
        tmask = tok < seq_len
        blk = tl.load(BT + b * stride_bt + tok // BS, mask=tmask, other=0)
        row = tok % BS
        kp = K + blk[:, None].to(tl.int64) * stride_kb + row[:, None] * stride_kt + h * stride_kh + offs_d[None, :]
        k = tl.load(kp, mask=tmask[:, None], other=0.0)
        vp = V + blk[:, None].to(tl.int64) * stride_vb + row[:, None] * stride_vt + h * stride_vh + offs_d[None, :]
        v = tl.load(vp, mask=tmask[:, None], other=0.0)
        if USE_DOT:
            qk = tl.dot(q.to(k.dtype), tl.trans(k))                       # [GP, TILE]
        else:
            qk = tl.sum(q[:, None, :] * k.to(tl.float32)[None, :, :], axis=2)
        qk = tl.where(tmask[None, :], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if USE_DOT:
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        else:
            acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v.to(tl.float32)[None, :, :], axis=1)
        m_i = m_new

    hq = h * G + offs_g
    if NSEG == 1:
        out = acc / tl.maximum(l_i, 1e-30)[:, None]  # seq_len 0 (padded rows) -> 0
        tl.store(O + b * stride_ot + hq[:, None] * stride_oh + offs_d[None, :],
                 out.to(O.dtype.element_ty), mask=gmask[:, None])
    else:
        # partials [B, HQ, NSEG, D], max/sum [B, HQ, NSEG] (m = -inf, l = 0 for empty segments)
        base = (b * (tl.num_programs(1) * G) + hq) * NSEG + s
        tl.store(PO + base[:, None] * D + offs_d[None, :], acc, mask=gmask[:, None])
        tl.store(PM + base, m_i, mask=gmask)
        tl.store(PL + base, l_i, mask=gmask)


@triton.jit
def _attn_tile(q, k, v, m_i, l_i, acc, tmask, MASKED: tl.constexpr):
    qk = tl.dot(q, tl.trans(k))                                                  # [GP, BS]
    if MASKED:
        qk = tl.where(tmask[None, :], qk, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(qk, axis=1))
    alpha = tl.exp2(m_i - m_new)
    p = tl.exp2(qk - m_new[:, None])
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return m_new, l_i, acc


@triton.jit
def _decode_attn_blk_kernel(
    Q, K, V, BT, SEQ, O, PO, PM, PL,
    scale,
    stride_qt, stride_qh,
    stride_kb, stride_kt, stride_kh,
    stride_vb, stride_vt, stride_vh,
    stride_bt,
    stride_ot, stride_oh,
    G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BS: tl.constexpr,
    NSEG: tl.constexpr, I64: tl.constexpr,
):
    """Same algorithm as _decode_attn_kernel with tile = KV block, and cheaper addressing.

    On BI-V150 a 1-warp streaming read reaches ~640 GB/s but the per-token gather above only
    ~285 GB/s: the per-element work (int64 address math, block-table lookup per token, masks)
    is the limit. Here each tile needs one scalar block-table load, the in-block offsets are
    loop-invariant, full tiles are loaded without masks and only the sequence's partial last
    tile (peeled out of the loop) is masked.
    """
    b = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.program_id(2)
    seq_len = tl.load(SEQ + b)
    tiles = tl.cdiv(seq_len, BS)
    full = seq_len // BS
    tiles_per_seg = tl.cdiv(tiles, NSEG)
    t_lo = s * tiles_per_seg
    t_hi = tl.minimum(t_lo + tiles_per_seg, tiles)
    t_full = tl.minimum(t_hi, full)

    offs_g = tl.arange(0, GP)
    offs_d = tl.arange(0, D)
    offs_t = tl.arange(0, BS)
    gmask = offs_g < G
    q = tl.load(Q + b * stride_qt + (h * G + offs_g)[:, None] * stride_qh + offs_d[None, :],
                mask=gmask[:, None], other=0.0)
    q = (q.to(tl.float32) * (scale * 1.4426950408889634)).to(K.dtype.element_ty)  # exp2 domain
    k_in = offs_t[:, None] * stride_kt + offs_d[None, :]
    v_in = offs_t[:, None] * stride_vt + offs_d[None, :]
    Kh = K + h * stride_kh
    Vh = V + h * stride_vh
    bt_row = BT + b * stride_bt

    m_i = tl.full((GP,), float("-inf"), tl.float32)
    l_i = tl.zeros((GP,), tl.float32)
    acc = tl.zeros((GP, D), tl.float32)
    for t in range(t_lo, t_full):
        blk = tl.load(bt_row + t)
        if I64:
            blk = blk.to(tl.int64)
        k = tl.load(Kh + blk * stride_kb + k_in)
        v = tl.load(Vh + blk * stride_vb + v_in)
        m_i, l_i, acc = _attn_tile(q, k, v, m_i, l_i, acc, offs_t, False)
    if (t_full < t_hi) & (t_full >= t_lo):  # the partial last tile, in the segment that owns it
        blk = tl.load(bt_row + t_full)
        if I64:
            blk = blk.to(tl.int64)
        tmask = t_full * BS + offs_t < seq_len
        k = tl.load(Kh + blk * stride_kb + k_in, mask=tmask[:, None], other=0.0)
        v = tl.load(Vh + blk * stride_vb + v_in, mask=tmask[:, None], other=0.0)
        m_i, l_i, acc = _attn_tile(q, k, v, m_i, l_i, acc, tmask, True)

    hq = h * G + offs_g
    if NSEG == 1:
        out = acc / tl.maximum(l_i, 1e-30)[:, None]  # seq_len 0 (padded rows) -> 0
        tl.store(O + b * stride_ot + hq[:, None] * stride_oh + offs_d[None, :],
                 out.to(O.dtype.element_ty), mask=gmask[:, None])
    else:
        base = (b * (tl.num_programs(1) * G) + hq) * NSEG + s
        tl.store(PO + base[:, None] * D + offs_d[None, :], acc, mask=gmask[:, None])
        tl.store(PM + base, m_i, mask=gmask)
        tl.store(PL + base, l_i, mask=gmask)


@triton.jit
def _decode_combine_kernel(PO, PM, PL, O, stride_ot, stride_oh, HQ,
                           D: tl.constexpr, NSEG: tl.constexpr):
    b = tl.program_id(0)
    hq = tl.program_id(1)
    offs_s = tl.arange(0, NSEG)
    offs_d = tl.arange(0, D)
    base = (b * HQ + hq) * NSEG
    m = tl.load(PM + base + offs_s)
    l = tl.load(PL + base + offs_s)
    m_max = tl.max(m, axis=0)
    w = tl.where(l > 0, tl.exp2(m - tl.maximum(m_max, -1e30)), 0.0)
    acc = tl.load(PO + (base + offs_s)[:, None] * D + offs_d[None, :])
    out = tl.sum(acc * w[:, None], axis=0) / tl.maximum(tl.sum(l * w, axis=0), 1e-30)
    tl.store(O + b * stride_ot + hq * stride_oh + offs_d, out.to(O.dtype.element_ty))


def decode_attention(q, k_cache, v_cache, block_table, seq_lens, out, scale,
                     tile=16, nseg=8, use_dot=True, num_warps=1, num_stages=1, ws=None):
    """q/out: [B, HQ, D]; k_cache/v_cache: [num_blocks, BS, HK, D] (any strides on blocks)."""
    B, HQ, D = q.shape
    _, BS, HK, _ = k_cache.shape
    G = HQ // HK
    GP = max(triton.next_power_of_2(G), 16 if use_dot else 1)
    assert BS % tile == 0 or tile % BS == 0
    if nseg > 1:
        if ws is None:
            ws = (torch.empty((B, HQ, nseg, D), device=q.device, dtype=torch.float32),
                  torch.empty((B, HQ, nseg), device=q.device, dtype=torch.float32),
                  torch.empty((B, HQ, nseg), device=q.device, dtype=torch.float32))
        po, pm, pl = ws
    else:
        po = pm = pl = out
    _decode_attn_kernel[(B, HK, nseg)](
        q, k_cache, v_cache, block_table, seq_lens, out, po, pm, pl, scale,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        block_table.stride(0), out.stride(0), out.stride(1),
        G=G, GP=GP, D=D, BS=BS, TILE=tile, NSEG=nseg, USE_DOT=use_dot,
        num_warps=num_warps, num_stages=num_stages)
    if nseg > 1:
        _decode_combine_kernel[(B, HQ)](po, pm, pl, out, out.stride(0), out.stride(1), HQ,
                                        D=D, NSEG=nseg, num_warps=4)
    return out


def decode_attention_blk(q, k_cache, v_cache, block_table, seq_lens, out, scale, nseg=8, gp8=False):
    """Block-aligned decode attention (tile = KV block size, 1 warp).

    gp8: pad the query-head group only to the next power of two (>= 8) instead of 16 rows; tl.dot with
    M = 8 compiles on BI-V150 and avoids the padded half of both dots (decode_kernel_variants_20261101)."""
    B, HQ, D = q.shape
    NB, BS, HK, _ = k_cache.shape
    G = HQ // HK
    GP = max(triton.next_power_of_2(G), 8 if gp8 else 16)
    # int32 block offsets suffice unless the cache spans 2^31 elements (fixed per run)
    i64 = NB * max(k_cache.stride(0), v_cache.stride(0)) >= 2 ** 31
    if nseg > 1:
        po = torch.empty((B, HQ, nseg, D), device=q.device, dtype=torch.float32)
        pm = torch.empty((B, HQ, nseg), device=q.device, dtype=torch.float32)
        pl = torch.empty((B, HQ, nseg), device=q.device, dtype=torch.float32)
    else:
        po = pm = pl = out
    _decode_attn_blk_kernel[(B, HK, nseg)](
        q, k_cache, v_cache, block_table, seq_lens, out, po, pm, pl, scale,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        block_table.stride(0), out.stride(0), out.stride(1),
        G=G, GP=GP, D=D, BS=BS, NSEG=nseg, I64=i64,
        num_warps=1, num_stages=1)
    if nseg > 1:
        _decode_combine_kernel[(B, HQ)](po, pm, pl, out, out.stride(0), out.stride(1), HQ,
                                        D=D, NSEG=nseg, num_warps=4)
    return out


_USE_BLK = os.environ.get("VLLM_FL_ILUVATAR_DECODE_BLK", "1") != "0"
# ASTRA-S14: per-batch segment table, on by default (VLLM_FL_ILUVATAR_DECODE_NSEG_TABLE=0 disables; decode_breakdown_20261101 eager sweep with serving-style
# interleaved K/V). The block kernel runs B * num_kv_heads * nseg one-warp programs; on BI-V150 it is fastest
# when that count is close to a multiple of 256, so nseg is chosen per CUDA-graph capture size.
_NSEG_TABLE_ON = os.environ.get("VLLM_FL_ILUVATAR_DECODE_NSEG_TABLE", "1") == "1"
_NSEG_TABLE = ((4, 32), (8, 16), (16, 8), (24, 16), (32, 4), (40, 16), (48, 8), (64, 2), (80, 8),
               (96, 4), (112, 8), (128, 1), (160, 4), (192, 2), (256, 1))


def _table_nseg(B):
    for cap, nseg in _NSEG_TABLE:
        if B <= cap:
            return nseg
    return 1


# ASTRA-S15: unpadded (GP=8) decode, on by default (VLLM_FL_ILUVATAR_DECODE_GP8=0 disables), with its own per-capture-size (nseg, gp8) table from the
# decode_kernel_variants_20261101 graph x42 sweep at ctx 4608/16896; B in (40, 48] keeps the padded S14 kernel
# (gp8 was 0.98-0.99x there). Beyond 256 the S14 choice (padded, nseg 1) is kept.
_GP8_ON = os.environ.get("VLLM_FL_ILUVATAR_DECODE_GP8", "1") == "1"
_GP8_TABLE = ((1, 64, True), (2, 64, True), (4, 32, True), (8, 16, True), (16, 8, True), (24, 32, True),
              (32, 4, True), (40, 16, True), (48, 8, False), (56, 8, True), (64, 2, True), (80, 8, True),
              (96, 8, True), (112, 8, True), (128, 1, True), (160, 4, True), (192, 4, True), (256, 4, True))


def _gp8_policy(B):
    for cap, nseg, gp8 in _GP8_TABLE:
        if B <= cap:
            return nseg, gp8
    return 1, False


def decode_attention_auto(q, k_cache, v_cache, block_table, seq_lens, out, scale, max_seqlen_k=None):
    """Decode attention with the configuration chosen on BI-V150 (ilu_attn_bench3/8: 16-token
    tiles, 1 warp, tl.dot; segments by batch size so CUDA-graph captures stay fixed)."""
    B = q.shape[0]
    gp8 = False
    if _GP8_ON:
        nseg, gp8 = _gp8_policy(B)
    elif _NSEG_TABLE_ON:
        nseg = _table_nseg(B)
    else:
        nseg = 16 if B <= 32 else (8 if B <= 64 else 4)
    if _USE_BLK and k_cache.shape[1] == 16:
        return decode_attention_blk(q, k_cache, v_cache, block_table, seq_lens, out, scale, nseg=nseg, gp8=gp8)
    tile = 16 if k_cache.shape[1] % 16 == 0 else k_cache.shape[1]
    return decode_attention(q, k_cache, v_cache, block_table, seq_lens, out, scale,
                            tile=tile, nseg=nseg, use_dot=True, num_warps=1)
