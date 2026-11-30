import triton
import triton.language as tl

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
def _kv_tile_staged(Kh,Vh,bt_row,t,kv_hi,offs_n,offs_d,stride_kb,stride_kt,stride_vb,stride_vt,
                    BS:tl.constexpr,TILE:tl.constexpr,MASKED:tl.constexpr,I64:tl.constexpr,PAGE_MODE:tl.constexpr,
                    K_STAGED:tl.constexpr,V_STAGED:tl.constexpr,D:tl.constexpr):
    if not K_STAGED and not V_STAGED:
        return _kv_tile_page_index(Kh,Vh,bt_row,t,kv_hi,offs_n,offs_d,stride_kb,stride_kt,stride_vb,stride_vt,BS,TILE,MASKED,I64,PAGE_MODE)
    else:
        tl.static_assert(PAGE_MODE == 1)
        tok = t * TILE + offs_n
        if not K_STAGED or not V_STAGED:
            pages = tl.arange(0,TILE//BS)
            logical_pages = t * (TILE//BS) + pages
            if MASKED:
                blocks = tl.load(bt_row+logical_pages,mask=logical_pages*BS<kv_hi,other=0)
            else:
                blocks = tl.load(bt_row+logical_pages)
            if I64:
                blocks = blocks.to(tl.int64)
            blk = tl.reshape(tl.broadcast_to(blocks[:,None],(TILE//BS,BS)),(TILE,))
            row = tok % BS
        if K_STAGED:
            kbase = Kh + t * TILE * D
            kptr = kbase + offs_d[:,None] + offs_n[None,:] * D
        else:
            kptr = Kh + blk[None,:] * stride_kb + row[None,:] * stride_kt + offs_d[:,None]
        if MASKED:
            k = tl.load(kptr,mask=tok[None,:]<kv_hi,other=0.0)
        else:
            k = tl.load(kptr)
        if V_STAGED:
            vbase = Vh + t * TILE * D
            vptr = vbase + offs_n[:,None] * D + offs_d[None,:]
        else:
            vptr = Vh + blk[:,None] * stride_vb + row[:,None] * stride_vt + offs_d[None,:]
        return k,vptr,tok

@triton.jit
def _prefill_qkv_staged_kernel(Q, K, V, O, BT, SEQ, CU, scale, num_seqs, stride_qt, stride_qh, stride_ot, stride_oh, stride_kb, stride_kt, stride_kh, stride_vb, stride_vt, stride_vh, stride_bt, G: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_M: tl.constexpr, TILE: tl.constexpr, I64: tl.constexpr, PAGE_MODE: tl.constexpr, PACKED: tl.constexpr, PRESCALE: tl.constexpr, QMASK: tl.constexpr, Q_PACK_STRIDE, SCALAR_BASE: tl.constexpr, QSTRIDE: tl.constexpr, K_STAGED: tl.constexpr, V_STAGED: tl.constexpr, KV_CAP, KV_HEADS: tl.constexpr):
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
    if PACKED:
        if SCALAR_BASE:
            qbase = Q + h * Q_PACK_STRIDE + (q_start + qb * BLOCK_Q) * G * D
            qptr = qbase + offs_m[:, None] * D + offs_d[None, :]
        else:
            qptr = Q + h * Q_PACK_STRIDE + ((q_start + tok_q) * G + offs_m % G)[:, None] * D + offs_d[None, :]
        if QMASK:
            q = tl.load(qptr, mask=row_ok[:, None], other=0.0)
        else:
            if QSTRIDE:
                q = tl.load(qptr, stride=D)
            else:
                q = tl.load(qptr)
    else:
        q = tl.load(Q + (q_start + tok_q)[:, None] * stride_qt + hq[:, None] * stride_qh + offs_d[None, :], mask=row_ok[:, None], other=0.0)
    if not (PACKED and PRESCALE):
        qk_scale = scale * 1.4426950408889634
        q = (q.to(tl.float32) * qk_scale).to(q.dtype)
    pos = ctx - q_len + tok_q
    pos_lo = ctx - q_len + qb * BLOCK_Q
    kv_hi = tl.minimum(ctx, pos_lo + BLOCK_Q)
    n_full = (pos_lo + 1) // TILE
    n_tiles = tl.cdiv(kv_hi, TILE)
    if K_STAGED:
        Kh = K + (i * KV_HEADS + h) * KV_CAP * D
    else:
        Kh = K + h * stride_kh
    if V_STAGED:
        Vh = V + (i * KV_HEADS + h) * KV_CAP * D
    else:
        Vh = V + h * stride_vh
    bt_row = BT + i * stride_bt
    m_i = tl.full((BLOCK_M,), float('-inf'), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    for t in range(0, n_full):
        k, vptr, tok = _kv_tile_staged(Kh, Vh, bt_row, t, kv_hi, offs_n, offs_d, stride_kb, stride_kt, stride_vb, stride_vt, BS, TILE, False, I64, PAGE_MODE, K_STAGED, V_STAGED, D)
        s = tl.dot(q, k)
        v = tl.load(vptr)
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    for t in range(n_full, n_tiles):
        k, vptr, tok = _kv_tile_staged(Kh, Vh, bt_row, t, kv_hi, offs_n, offs_d, stride_kb, stride_kt, stride_vb, stride_vt, BS, TILE, True, I64, PAGE_MODE, K_STAGED, V_STAGED, D)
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
