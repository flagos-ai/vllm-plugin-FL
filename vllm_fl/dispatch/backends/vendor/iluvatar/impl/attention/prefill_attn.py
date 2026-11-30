# SPDX-License-Identifier: Apache-2.0
"""Prefill / mixed-batch attention for Iluvatar.

vLLM's unified attention launcher fixes BLOCK_M = 16 query rows per program for GQA 8:1,
i.e. 2 query tokens per program, and streams the whole KV range for every such pair; on
BI-V150 the 2D (prefill) path then runs at ~3.4 TFLOPS. With 16-32 query tokens per
program (BLOCK_M = 128-256), wider KV tiles and more warps the same kernel reaches
22-30 TFLOPS (ilu_prefill_bench*.py).

``_prefill_paged_kernel`` does the same work split with a leaner body and reaches 33-37
TFLOPS at 256 x 128 / 16 warps (ilu_prefill_bench6.py):
  * K is loaded directly as a [HEAD_SIZE, TILE] tile; on BI-V150 tl.trans of a loaded
    [TILE, HEAD_SIZE] tile costs ~10x in a dense FlashAttention (ilu_fa_ablate.py);
  * KV tiles visible to every row of the query block are loaded and computed without
    masks; only the tiles on the causal diagonal are masked;
  * exp2 softmax, int32 offsets when the cache spans < 2^31 elements, no feature branches.
VLLM_FL_ILUVATAR_PREFILL_V3=0 keeps vLLM's kernel (with the launch config above).

``split_attention`` handles a batch reordered decode-first (see patch_triton_attn.py):
the leading single-token sequences go to the decode kernel (decode_attn.py), the rest to
``prefill_attention``, so a large query tile is never spent on a one-token sequence.
"""

import os

import torch
import triton
import triton.language as tl
from vllm.logger import init_logger
from vllm.v1.attention.ops import triton_unified_attention as _ua

from .decode_attn import decode_attention_auto

_USE_V3 = os.environ.get("VLLM_FL_ILUVATAR_PREFILL_V3", "1") != "0"
_USE_LATE_V = os.environ.get("VLLM_FL_ILUVATAR_PREFILL_LATE_V", "1") != "0"
_USE_QSCALE = os.environ.get("VLLM_FL_ILUVATAR_PREFILL_QSCALE", "1") != "0"
_USE_PAGES = os.environ.get("VLLM_FL_ILUVATAR_PREFILL_PAGES", "1") != "0"
_USE_STAGED = os.environ.get("VLLM_FL_ILUVATAR_PREFILL_QKV_STAGE", "1") != "0"
logger = init_logger(__name__)


@triton.jit
def _find_seq(cu_seqlens_q, pid, num_seqs, BLOCK_Q: tl.constexpr):
    """Index of the sequence owning program ``pid`` (programs per sequence: q_len // BLOCK_Q + 1)."""
    lo = 0
    hi = num_seqs
    while lo < hi:
        mid = (lo + hi) // 2
        if tl.load(cu_seqlens_q + mid) // BLOCK_Q + mid <= pid:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


@triton.jit
def _kv_tile(Kh, Vh, bt_row, t, kv_hi, offs_n, offs_d, stride_kb, stride_kt, stride_vb, stride_vt,
             BS: tl.constexpr, TILE: tl.constexpr, MASKED: tl.constexpr, I64: tl.constexpr):
    tok = t * TILE + offs_n
    if MASKED:
        nmask = tok < kv_hi
        blk = tl.load(bt_row + tok // BS, mask=nmask, other=0)
    else:
        blk = tl.load(bt_row + tok // BS)
    if I64:
        blk = blk.to(tl.int64)
    row = tok % BS
    koff = blk[None, :] * stride_kb + row[None, :] * stride_kt + offs_d[:, None]   # [D, TILE]
    voff = blk[:, None] * stride_vb + row[:, None] * stride_vt + offs_d[None, :]   # [TILE, D]
    if MASKED:
        k = tl.load(Kh + koff, mask=nmask[None, :], other=0.0)
        v = tl.load(Vh + voff, mask=nmask[:, None], other=0.0)
    else:
        k = tl.load(Kh + koff)
        v = tl.load(Vh + voff)
    return k, v, tok


@triton.jit
def _prefill_paged_kernel(
    Q, K, V, O, BT, SEQ, CU,
    scale, num_seqs,
    stride_qt, stride_qh, stride_ot, stride_oh,
    stride_kb, stride_kt, stride_kh, stride_vb, stride_vt, stride_vh, stride_bt,
    G: tl.constexpr, D: tl.constexpr, BS: tl.constexpr,
    BLOCK_Q: tl.constexpr, BLOCK_M: tl.constexpr, TILE: tl.constexpr, I64: tl.constexpr,
):
    pid = tl.program_id(0)
    h = tl.program_id(1)
    i = _find_seq(CU, pid, num_seqs, BLOCK_Q)
    q_start = tl.load(CU + i)
    q_len = tl.load(CU + i + 1) - q_start
    qb = pid - (q_start // BLOCK_Q + i)
    if qb * BLOCK_Q >= q_len:
        return
    ctx = tl.load(SEQ + i)

    # rows: BLOCK_Q query tokens x the G query heads sharing KV head h
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, TILE)
    offs_d = tl.arange(0, D)
    tok_q = qb * BLOCK_Q + offs_m // G
    hq = h * G + offs_m % G
    row_ok = tok_q < q_len
    q = tl.load(Q + (q_start + tok_q)[:, None] * stride_qt + hq[:, None] * stride_qh + offs_d[None, :],
                mask=row_ok[:, None], other=0.0)
    qk_scale = scale * 1.4426950408889634                       # exp2 domain
    pos = ctx - q_len + tok_q                                   # absolute position of each row
    pos_lo = ctx - q_len + qb * BLOCK_Q                         # first row's position
    kv_hi = tl.minimum(ctx, pos_lo + BLOCK_Q)                   # keys needed by the last row
    n_full = (pos_lo + 1) // TILE                               # tiles visible to every row
    n_tiles = tl.cdiv(kv_hi, TILE)

    Kh = K + h * stride_kh
    Vh = V + h * stride_vh
    bt_row = BT + i * stride_bt
    m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    for t in range(0, n_full):
        k, v, tok = _kv_tile(Kh, Vh, bt_row, t, kv_hi, offs_n, offs_d, stride_kb, stride_kt,
                             stride_vb, stride_vt, BS, TILE, False, I64)
        s = tl.dot(q, k) * qk_scale
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    for t in range(n_full, n_tiles):
        k, v, tok = _kv_tile(Kh, Vh, bt_row, t, kv_hi, offs_n, offs_d, stride_kb, stride_kt,
                             stride_vb, stride_vt, BS, TILE, True, I64)
        s = tl.dot(q, k) * qk_scale
        s = tl.where(tok[None, :] <= pos[:, None], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    out = acc / tl.maximum(l_i, 1e-30)[:, None]                 # l = 0 only for padded rows
    tl.store(O + (q_start + tok_q)[:, None] * stride_ot + hq[:, None] * stride_oh + offs_d[None, :],
             out.to(O.dtype.element_ty), mask=row_ok[:, None])


# ASTRA-S3: late V load makes a 256-token KV tile fit in shared memory.
@triton.jit
def _kv_tile_late_v(Kh, Vh, bt_row, t, kv_hi, offs_n, offs_d, stride_kb, stride_kt, stride_vb, stride_vt, BS: tl.constexpr, TILE: tl.constexpr, MASKED: tl.constexpr, I64: tl.constexpr):
    tok = t * TILE + offs_n
    if MASKED:
        nmask = tok < kv_hi
        blk = tl.load(bt_row + tok // BS, mask=nmask, other=0)
    else:
        blk = tl.load(bt_row + tok // BS)
    if I64:
        blk = blk.to(tl.int64)
    row = tok % BS
    koff = blk[None, :] * stride_kb + row[None, :] * stride_kt + offs_d[:, None]
    voff = blk[:, None] * stride_vb + row[:, None] * stride_vt + offs_d[None, :]
    if MASKED:
        k = tl.load(Kh + koff, mask=nmask[None, :], other=0.0)
    else:
        k = tl.load(Kh + koff)
    return (k, Vh + voff, tok)

@triton.jit
def _prefill_paged_late_v_kernel(Q, K, V, O, BT, SEQ, CU, scale, num_seqs, stride_qt, stride_qh, stride_ot, stride_oh, stride_kb, stride_kt, stride_kh, stride_vb, stride_vt, stride_vh, stride_bt, G: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_M: tl.constexpr, TILE: tl.constexpr, I64: tl.constexpr):
    pid = tl.program_id(0)
    h = tl.program_id(1)
    i = _find_seq(CU, pid, num_seqs, BLOCK_Q)
    q_start = tl.load(CU + i)
    q_len = tl.load(CU + i + 1) - q_start
    qb = pid - (q_start // BLOCK_Q + i)
    if qb * BLOCK_Q >= q_len:
        return
    ctx = tl.load(SEQ + i)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, TILE)
    offs_d = tl.arange(0, D)
    tok_q = qb * BLOCK_Q + offs_m // G
    hq = h * G + offs_m % G
    row_ok = tok_q < q_len
    q = tl.load(Q + (q_start + tok_q)[:, None] * stride_qt + hq[:, None] * stride_qh + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    qk_scale = scale * 1.4426950408889634
    pos = ctx - q_len + tok_q
    pos_lo = ctx - q_len + qb * BLOCK_Q
    kv_hi = tl.minimum(ctx, pos_lo + BLOCK_Q)
    n_full = (pos_lo + 1) // TILE
    n_tiles = tl.cdiv(kv_hi, TILE)
    Kh = K + h * stride_kh
    Vh = V + h * stride_vh
    bt_row = BT + i * stride_bt
    m_i = tl.full((BLOCK_M,), float('-inf'), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    for t in range(0, n_full):
        k, vptr, tok = _kv_tile_late_v(Kh, Vh, bt_row, t, kv_hi, offs_n, offs_d, stride_kb, stride_kt, stride_vb, stride_vt, BS, TILE, False, I64)
        s = tl.dot(q, k) * qk_scale
        v = tl.load(vptr)
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    for t in range(n_full, n_tiles):
        k, vptr, tok = _kv_tile_late_v(Kh, Vh, bt_row, t, kv_hi, offs_n, offs_d, stride_kb, stride_kt, stride_vb, stride_vt, BS, TILE, True, I64)
        s = tl.dot(q, k) * qk_scale
        s = tl.where(tok[None, :] <= pos[:, None], s, float('-inf'))
        v = tl.load(vptr, mask=tok[:, None] < kv_hi, other=0.0)
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    out = acc / tl.maximum(l_i, 1e-30)[:, None]
    tl.store(O + (q_start + tok_q)[:, None] * stride_ot + hq[:, None] * stride_oh + offs_d[None, :], out.to(O.dtype.element_ty), mask=row_ok[:, None])

def _prefill_late_v(q, k, v, out, cu_seqlens_q, seqused_k, block_table, scale, block_q=None, tile=256, num_warps=16):
    num_seqs = seqused_k.shape[0]
    num_tokens, num_query_heads, head_size = q.shape
    num_blocks, block_size, num_kv_heads, _ = k.shape
    g = num_query_heads // num_kv_heads
    if block_q is None:
        block_q = max(256 // g, 1)
    i64 = num_blocks * max(k.stride(0), v.stride(0)) >= 2 ** 31
    grid = (num_tokens // block_q + num_seqs, num_kv_heads)
    _prefill_paged_late_v_kernel[grid](q, k, v, out, block_table, seqused_k, cu_seqlens_q, scale, num_seqs, q.stride(0), q.stride(1), out.stride(0), out.stride(1), k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2), block_table.stride(0), G=g, D=head_size, BS=block_size, BLOCK_Q=block_q, BLOCK_M=block_q * g, TILE=tile, I64=i64, num_warps=num_warps, num_stages=1)
    return out


# ASTRA-S4: pre-scale Q once; preserve the S3 kernel as a fallback.
@triton.jit
def _prefill_paged_qscale_kernel(Q, K, V, O, BT, SEQ, CU, scale, num_seqs, stride_qt, stride_qh, stride_ot, stride_oh, stride_kb, stride_kt, stride_kh, stride_vb, stride_vt, stride_vh, stride_bt, G: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_M: tl.constexpr, TILE: tl.constexpr, I64: tl.constexpr):
    pid = tl.program_id(0)
    h = tl.program_id(1)
    i = _find_seq(CU, pid, num_seqs, BLOCK_Q)
    q_start = tl.load(CU + i)
    q_len = tl.load(CU + i + 1) - q_start
    qb = pid - (q_start // BLOCK_Q + i)
    if qb * BLOCK_Q >= q_len:
        return
    ctx = tl.load(SEQ + i)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, TILE)
    offs_d = tl.arange(0, D)
    tok_q = qb * BLOCK_Q + offs_m // G
    hq = h * G + offs_m % G
    row_ok = tok_q < q_len
    q = tl.load(Q + (q_start + tok_q)[:, None] * stride_qt + hq[:, None] * stride_qh + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    qk_scale = scale * 1.4426950408889634
    q = (q.to(tl.float32) * qk_scale).to(q.dtype)
    pos = ctx - q_len + tok_q
    pos_lo = ctx - q_len + qb * BLOCK_Q
    kv_hi = tl.minimum(ctx, pos_lo + BLOCK_Q)
    n_full = (pos_lo + 1) // TILE
    n_tiles = tl.cdiv(kv_hi, TILE)
    Kh = K + h * stride_kh
    Vh = V + h * stride_vh
    bt_row = BT + i * stride_bt
    m_i = tl.full((BLOCK_M,), float('-inf'), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    for t in range(0, n_full):
        k, vptr, tok = _kv_tile_late_v(Kh, Vh, bt_row, t, kv_hi, offs_n, offs_d, stride_kb, stride_kt, stride_vb, stride_vt, BS, TILE, False, I64)
        s = tl.dot(q, k)
        v = tl.load(vptr)
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    for t in range(n_full, n_tiles):
        k, vptr, tok = _kv_tile_late_v(Kh, Vh, bt_row, t, kv_hi, offs_n, offs_d, stride_kb, stride_kt, stride_vb, stride_vt, BS, TILE, True, I64)
        s = tl.dot(q, k)
        s = tl.where(tok[None, :] <= pos[:, None], s, float('-inf'))
        v = tl.load(vptr, mask=tok[:, None] < kv_hi, other=0.0)
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    out = acc / tl.maximum(l_i, 1e-30)[:, None]
    tl.store(O + (q_start + tok_q)[:, None] * stride_ot + hq[:, None] * stride_oh + offs_d[None, :], out.to(O.dtype.element_ty), mask=row_ok[:, None])

def _prefill_qscale(q, k, v, out, cu_seqlens_q, seqused_k, block_table, scale, block_q=None, tile=256, num_warps=16):
    num_seqs = seqused_k.shape[0]
    num_tokens, num_query_heads, head_size = q.shape
    num_blocks, block_size, num_kv_heads, _ = k.shape
    g = num_query_heads // num_kv_heads
    if block_q is None:
        block_q = max(256 // g, 1)
    i64 = num_blocks * max(k.stride(0), v.stride(0)) >= 2 ** 31
    grid = (num_tokens // block_q + num_seqs, num_kv_heads)
    _prefill_paged_qscale_kernel[grid](q, k, v, out, block_table, seqused_k, cu_seqlens_q, scale, num_seqs, q.stride(0), q.stride(1), out.stride(0), out.stride(1), k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2), block_table.stride(0), G=g, D=head_size, BS=block_size, BLOCK_Q=block_q, BLOCK_M=block_q * g, TILE=tile, I64=i64, num_warps=num_warps, num_stages=1)
    return out


# ASTRA-S7: tested page-index broadcast; PAGE_MODE is fixed to 1.
@triton.jit
def _kv_tile_page_index(Kh, Vh, bt_row, t, kv_hi, offs_n, offs_d, stride_kb, stride_kt, stride_vb, stride_vt, BS: tl.constexpr, TILE: tl.constexpr, MASKED: tl.constexpr, I64: tl.constexpr, PAGE_MODE: tl.constexpr):
    if PAGE_MODE == 0:
        tok = t * TILE + offs_n
        if MASKED:
            nmask = tok < kv_hi
            blk = tl.load(bt_row + tok // BS, mask=nmask, other=0)
        else:
            blk = tl.load(bt_row + tok // BS)
        if I64:
            blk = blk.to(tl.int64)
        row = tok % BS
        koff = blk[None, :] * stride_kb + row[None, :] * stride_kt + offs_d[:, None]
        voff = blk[:, None] * stride_vb + row[:, None] * stride_vt + offs_d[None, :]
        if MASKED:
            k = tl.load(Kh + koff, mask=nmask[None, :], other=0.0)
        else:
            k = tl.load(Kh + koff)
        return (k, Vh + voff, tok)
    else:
        pages = tl.arange(0, TILE // BS)
        within = tl.arange(0, BS)
        logical_pages = t * (TILE // BS) + pages
        if MASKED:
            blocks = tl.load(bt_row + logical_pages, mask=logical_pages * BS < kv_hi, other=0)
        else:
            blocks = tl.load(bt_row + logical_pages)
        if I64:
            blocks = blocks.to(tl.int64)
        tok = t * TILE + offs_n
        if PAGE_MODE == 1:
            blk = tl.reshape(tl.broadcast_to(blocks[:, None], (TILE // BS, BS)), (TILE,))
            row = tok % BS
            koff = blk[None, :] * stride_kb + row[None, :] * stride_kt + offs_d[:, None]
            voff = blk[:, None] * stride_vb + row[:, None] * stride_vt + offs_d[None, :]
            if MASKED:
                k = tl.load(Kh + koff, mask=tok[None, :] < kv_hi, other=0.0)
            else:
                k = tl.load(Kh + koff)
            return (k, Vh + voff, tok)
        else:
            tok_page = logical_pages[:, None] * BS + within[None, :]
            koff = blocks[None, :, None] * stride_kb + within[None, None, :] * stride_kt + offs_d[:, None, None]
            voff = blocks[:, None, None] * stride_vb + within[None, :, None] * stride_vt + offs_d[None, None, :]
            if MASKED:
                k_page = tl.load(Kh + koff, mask=tok_page[None, :, :] < kv_hi, other=0.0)
            else:
                k_page = tl.load(Kh + koff)
            k = tl.reshape(k_page, (offs_d.shape[0], TILE))
            vptr = tl.reshape(Vh + voff, (TILE, offs_d.shape[0]))
            return (k, vptr, tok)

@triton.jit
def _prefill_paged_qscale_pages_kernel(Q, K, V, O, BT, SEQ, CU, scale, num_seqs, stride_qt, stride_qh, stride_ot, stride_oh, stride_kb, stride_kt, stride_kh, stride_vb, stride_vt, stride_vh, stride_bt, G: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_M: tl.constexpr, TILE: tl.constexpr, I64: tl.constexpr, PAGE_MODE: tl.constexpr):
    pid = tl.program_id(0)
    h = tl.program_id(1)
    i = _find_seq(CU, pid, num_seqs, BLOCK_Q)
    q_start = tl.load(CU + i)
    q_len = tl.load(CU + i + 1) - q_start
    qb = pid - (q_start // BLOCK_Q + i)
    if qb * BLOCK_Q >= q_len:
        return
    ctx = tl.load(SEQ + i)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, TILE)
    offs_d = tl.arange(0, D)
    tok_q = qb * BLOCK_Q + offs_m // G
    hq = h * G + offs_m % G
    row_ok = tok_q < q_len
    q = tl.load(Q + (q_start + tok_q)[:, None] * stride_qt + hq[:, None] * stride_qh + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    qk_scale = scale * 1.4426950408889634
    q = (q.to(tl.float32) * qk_scale).to(q.dtype)
    pos = ctx - q_len + tok_q
    pos_lo = ctx - q_len + qb * BLOCK_Q
    kv_hi = tl.minimum(ctx, pos_lo + BLOCK_Q)
    n_full = (pos_lo + 1) // TILE
    n_tiles = tl.cdiv(kv_hi, TILE)
    Kh = K + h * stride_kh
    Vh = V + h * stride_vh
    bt_row = BT + i * stride_bt
    m_i = tl.full((BLOCK_M,), float('-inf'), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    for t in range(0, n_full):
        k, vptr, tok = _kv_tile_page_index(Kh, Vh, bt_row, t, kv_hi, offs_n, offs_d, stride_kb, stride_kt, stride_vb, stride_vt, BS, TILE, False, I64, PAGE_MODE)
        s = tl.dot(q, k)
        v = tl.load(vptr)
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    for t in range(n_full, n_tiles):
        k, vptr, tok = _kv_tile_page_index(Kh, Vh, bt_row, t, kv_hi, offs_n, offs_d, stride_kb, stride_kt, stride_vb, stride_vt, BS, TILE, True, I64, PAGE_MODE)
        s = tl.dot(q, k)
        s = tl.where(tok[None, :] <= pos[:, None], s, float('-inf'))
        v = tl.load(vptr, mask=tok[:, None] < kv_hi, other=0.0)
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    out = acc / tl.maximum(l_i, 1e-30)[:, None]
    tl.store(O + (q_start + tok_q)[:, None] * stride_ot + hq[:, None] * stride_oh + offs_d[None, :], out.to(O.dtype.element_ty), mask=row_ok[:, None])

def _prefill_qscale_pages(q, k, v, out, cu_seqlens_q, seqused_k, block_table, scale, block_q=None, tile=256, num_warps=16):
    num_seqs = seqused_k.shape[0]
    num_tokens, num_query_heads, head_size = q.shape
    num_blocks, block_size, num_kv_heads, _ = k.shape
    g = num_query_heads // num_kv_heads
    if block_q is None:
        block_q = max(256 // g, 1)
    i64 = num_blocks * max(k.stride(0), v.stride(0)) >= 2 ** 31
    grid = (num_tokens // block_q + num_seqs, num_kv_heads)
    _prefill_paged_qscale_pages_kernel[grid](q, k, v, out, block_table, seqused_k, cu_seqlens_q, scale, num_seqs, q.stride(0), q.stride(1), out.stride(0), out.stride(1), k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2), block_table.stride(0), G=g, D=head_size, BS=block_size, BLOCK_Q=block_q, BLOCK_M=block_q * g, TILE=tile, I64=i64, num_warps=num_warps, num_stages=1, PAGE_MODE=1)
    return out


def _v3_ok(q, k, v, q_descale, k_descale, v_descale) -> bool:
    num_query_heads, head_size = q.shape[1], q.shape[2]
    g = num_query_heads // k.shape[2]
    # vLLM also supplies descale tensors for unquantized KV. They are unused
    # when Q/K/V share the supported 16-bit dtype; only quantized attention
    # reads them. Requiring None here silently disabled this path in serving.
    return (_USE_V3
            and k.dtype == q.dtype and v.dtype == q.dtype and q.dtype in (torch.bfloat16, torch.float16)
            and head_size == triton.next_power_of_2(head_size) and g & (g - 1) == 0 and g <= 32
            and k.stride(3) == 1 and v.stride(3) == 1 and q.stride(2) == 1
            and k.shape[1] <= 128 and 128 % k.shape[1] == 0)


def _prefill_v3(q, k, v, out, cu_seqlens_q, seqused_k, block_table, scale,
                block_q=None, tile=128, num_warps=16):
    num_seqs = seqused_k.shape[0]
    num_tokens, num_query_heads, head_size = q.shape
    num_blocks, block_size, num_kv_heads, _ = k.shape
    g = num_query_heads // num_kv_heads
    if block_q is None:
        block_q = max(256 // g, 1)
    i64 = num_blocks * max(k.stride(0), v.stride(0)) >= 2 ** 31
    grid = (num_tokens // block_q + num_seqs, num_kv_heads)
    _prefill_paged_kernel[grid](
        q, k, v, out, block_table, seqused_k, cu_seqlens_q,
        scale, num_seqs,
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2),
        block_table.stride(0),
        G=g, D=head_size, BS=block_size, BLOCK_Q=block_q, BLOCK_M=block_q * g, TILE=tile, I64=i64,
        num_warps=num_warps, num_stages=1)
    return out


def _prefill_config(num_tokens: int, num_seqs: int) -> tuple[int, int, int]:
    """(BLOCK_M, TILE, num_warps) for vLLM's kernel: long chunks prefer 256 x 128 tiles with
    16 warps; batches with short sequences (many padded query rows) prefer 128 x 64 with 8 warps."""
    if num_seqs > 0 and num_tokens // num_seqs >= 256:
        return 256, 128, 16
    return 128, 64, 8


def prefill_attention(q, k, v, out, cu_seqlens_q, seqused_k, block_table, scale,
                      q_descale=None, k_descale=None, v_descale=None,
                      block_m=None, tile=None, num_warps=None, context_bound=None):
    """Causal varlen attention over a paged KV cache.

    Plain features only (no alibi / sinks / softcap / sliding window / quantized KV /
    output scale / prefix-LM); same arguments as vLLM passes for such a layer. Explicit
    block_m / tile / num_warps select vLLM's 2D unified kernel with that config."""
    if block_m is None and _v3_ok(q, k, v, q_descale, k_descale, v_descale):
        # The wide-tile path is validated for MiniCPM's 16/2 heads, D128, BS16.
        # Other supported layouts retain the verified S2 kernel.
        if (_USE_LATE_V and q.shape[1] == 16 and q.shape[2] == 128
                and k.shape[1] == 16 and k.shape[2] == 2
                and k.shape[0] * max(k.stride(0), v.stride(0)) < 2 ** 31):
            if _USE_QSCALE:
                if _USE_PAGES:
                    if _USE_STAGED:
                        from .qkv_stage import MIN_STAGING_WORK, staged_attention
                        staged = staged_attention(q, k, v, out, cu_seqlens_q, seqused_k, block_table, scale, context_bound,
                                                  min_work=MIN_STAGING_WORK)
                        if staged is not None:
                            logger.info_once("Iluvatar attention: bounded Q/K/V SME staging in use")
                            return staged
                    logger.info_once("Iluvatar attention: paged prefill page-index broadcast with pre-scaled Q in use")
                    return _prefill_qscale_pages(q, k, v, out, cu_seqlens_q, seqused_k, block_table, scale)
                logger.info_once("Iluvatar attention: paged prefill tile256 with pre-scaled Q in use")
                return _prefill_qscale(q, k, v, out, cu_seqlens_q, seqused_k, block_table, scale)
            logger.info_once("Iluvatar attention: paged prefill tile256 with late V in use")
            return _prefill_late_v(q, k, v, out, cu_seqlens_q, seqused_k, block_table, scale)
        logger.info_once("Iluvatar attention: paged prefill kernel in use")
        return _prefill_v3(q, k, v, out, cu_seqlens_q, seqused_k, block_table, scale)
    num_seqs = seqused_k.shape[0]
    num_tokens, num_query_heads, head_size = q.shape
    num_kv_heads = k.shape[2]
    num_queries_per_kv = num_query_heads // num_kv_heads
    if block_m is None:
        block_m, tile, num_warps = _prefill_config(num_tokens, num_seqs)
    block_m = max(block_m, triton.next_power_of_2(num_queries_per_kv))
    block_q = block_m // num_queries_per_kv
    head_size_padded = triton.next_power_of_2(head_size)
    grid = (num_tokens // block_q + num_seqs, num_kv_heads)
    _ua.kernel_unified_attention[grid](
        output_ptr=out, segm_output_ptr=out, segm_max_ptr=out, segm_expsum_ptr=out,
        query_ptr=q, key_cache_ptr=k, value_cache_ptr=v, sink_ptr=None,
        block_tables_ptr=block_table, seq_lens_ptr=seqused_k, alibi_slopes_ptr=None,
        qq_bias_ptr=None, k_scale_cache_ptr=k, v_scale_cache_ptr=v,
        scale=scale, q_scale=q_descale, k_scale=k_descale, v_scale=v_descale,
        out_scale=1.0, softcap=0,
        num_query_heads=num_query_heads, num_queries_per_kv=num_queries_per_kv,
        block_table_stride=block_table.stride(0),
        query_stride_0=q.stride(0), query_stride_1=q.stride(1),
        output_stride_0=out.stride(0), output_stride_1=out.stride(1),
        qq_bias_stride_0=0,
        BLOCK_SIZE=v.shape[1], TILE_SIZE=tile, HEAD_SIZE=head_size,
        HEAD_SIZE_PADDED=head_size_padded,
        USE_ALIBI_SLOPES=False, USE_ALIBI_SQRT=False, USE_QQ_BIAS=False, USE_SOFTCAP=False,
        USE_SINKS=False, SLIDING_WINDOW=0, USE_CAUSAL=True, USE_PER_SEQ_CAUSAL=False,
        per_seq_causal_ptr=None, USE_MM_PREFIX=False, MAX_MM_RANGES=0, mm_prefix_range_ptr=None,
        stride_k_cache_0=k.stride(0), stride_k_cache_1=k.stride(1),
        stride_k_cache_2=k.stride(2), stride_k_cache_3=k.stride(3),
        stride_v_cache_0=v.stride(0), stride_v_cache_1=v.stride(1),
        stride_v_cache_2=v.stride(2), stride_v_cache_3=v.stride(3),
        stride_ks_blk=0, stride_ks_slot=0, stride_ks_head=0,
        stride_vs_blk=0, stride_vs_slot=0, stride_vs_head=0,
        query_start_len_ptr=cu_seqlens_q, BLOCK_Q=block_q, num_seqs=num_seqs, BLOCK_M=block_m,
        NUM_SEGMENTS_PER_SEQ=1, USE_FP8=False, IS_3D=False, KV_QUANT_MODE=0, Q_IS_FP8=False,
        CHUNK_LOOKBACK=-1, CHUNK_SIZE=-1, USE_TD=False, USE_TD_QO=False,
        num_warps=num_warps, num_stages=1,
    )
    return out


def split_attention(q, k, v, out, cu_seqlens_q, seqused_k, block_table, scale, num_decodes,
                    q_descale=None, k_descale=None, v_descale=None, context_bound=None):
    """Mixed batch with the first ``num_decodes`` sequences being single-token decodes."""
    num_seqs = seqused_k.shape[0]
    nd = num_decodes
    if nd > 0:
        decode_attention_auto(q[:nd], k, v, block_table[:nd], seqused_k[:nd], out[:nd], scale)
    if nd < num_seqs:
        cu_p = cu_seqlens_q[nd:num_seqs + 1] - nd
        prefill_attention(q[nd:], k, v, out[nd:], cu_p, seqused_k[nd:], block_table[nd:], scale,
                          q_descale, k_descale, v_descale, context_bound=context_bound)
    return out
