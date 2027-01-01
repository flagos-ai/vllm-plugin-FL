# SPDX-License-Identifier: Apache-2.0
"""HQ8 paged prefill for causal, spatial-union and direct TopK layouts."""

import torch
import triton
import triton.language as tl

from .decode import hy4_hq8_chunked_partial


@triton.jit
def _qpack_causal(
    q,
    kv,
    block_table,
    pack_req,
    q_abs,
    causal_end,
    sink,
    scale,
    out,
    mx,
    lse,
    stride_qm: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_kvn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_mxm: tl.constexpr,
    stride_lsem: tl.constexpr,
    SQ,
    N_REQUESTS,
    N_CACHE_BLOCKS,
    N_TABLE_BLOCKS,
    BLK: tl.constexpr,
    PAGE: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    QK_BDP: tl.constexpr,
    PV_BDP: tl.constexpr,
    HQ: tl.constexpr,
):
    DP: tl.constexpr = 512
    pid = tl.program_id(0)
    row = tl.arange(0, BH)
    req = tl.load(pack_req + pid)
    req_valid = (req >= 0) & (req < N_REQUESTS)
    safe_req = tl.where(req_valid, req, 0).to(tl.int64)
    aref = tl.load(q_abs + pid * BH + row)
    hi = row % HQ
    real = req_valid & (aref >= 0) & (aref < SQ)
    sq = tl.where(real, aref, 0).to(tl.int64)
    qbase = sq[:, None] * stride_qm + hi[:, None] * stride_qh
    dk = tl.arange(0, QK_BDP)
    dv = tl.arange(0, PV_BDP)
    dr = tl.arange(0, 64)
    tk = tl.arange(0, BK)

    # Preserve the approved R6-D compute order and complete Q residency.
    # The launcher fixes QK_BDP=PV_BDP=256; the 128 branches are compile-time dead.
    q0 = tl.load(q + qbase + dk[None, :], mask=real[:, None], other=0.0)
    q1 = tl.load(q + qbase + QK_BDP + dk[None, :], mask=real[:, None], other=0.0)
    if QK_BDP == 128:
        q2 = tl.load(
            q + qbase + 2 * QK_BDP + dk[None, :], mask=real[:, None], other=0.0
        )
        q3 = tl.load(
            q + qbase + 3 * QK_BDP + dk[None, :], mask=real[:, None], other=0.0
        )
    qr = tl.load(q + qbase + DP + dr[None, :], mask=real[:, None], other=0.0)
    ce = tl.load(causal_end + sq, mask=real, other=0)

    max_log = tl.full([BH], float("-inf"), tl.float32)
    z = tl.zeros([BH], tl.float32)
    acc0 = tl.zeros([BH, PV_BDP], tl.float32)
    acc1 = tl.zeros([BH, PV_BDP], tl.float32)
    if PV_BDP == 128:
        acc2 = tl.zeros([BH, PV_BDP], tl.float32)
        acc3 = tl.zeros([BH, PV_BDP], tl.float32)

    max_len = tl.max(ce, axis=0)
    n_pages = tl.cdiv(max_len, PAGE)
    for page in range(n_pages):
        for sub in range(PAGE // BK):
            base = page * PAGE + sub * BK
            kpos = base + tk
            # BK divides BLK and PAGE: one tile never crosses a physical block.
            logical_block = base // BLK
            in_table = req_valid & (base < max_len) & (logical_block < N_TABLE_BLOCKS)
            safe_logical_block = tl.where(in_table, logical_block, 0).to(tl.int64)
            table_offset = safe_req * N_TABLE_BLOCKS + safe_logical_block
            physical_block = tl.load(
                block_table + table_offset, mask=in_table, other=-1
            )
            valid_block = (
                in_table & (physical_block >= 0) & (physical_block < N_CACHE_BLOCKS)
            )
            valid_slot = valid_block & (kpos < max_len)
            slot = physical_block.to(tl.int64) * BLK + kpos % BLK
            slot = tl.where(valid_slot, slot, 0)

            kbase = kv + slot[None, :] * stride_kvn
            k0 = tl.load(kbase + dk[:, None], mask=valid_slot[None, :], other=0.0)
            qk = tl.dot(q0, k0, out_dtype=tl.float32)
            k1 = tl.load(
                kbase + QK_BDP + dk[:, None], mask=valid_slot[None, :], other=0.0
            )
            qk = tl.dot(q1, k1, qk, out_dtype=tl.float32)
            if QK_BDP == 128:
                k2 = tl.load(
                    kbase + 2 * QK_BDP + dk[:, None],
                    mask=valid_slot[None, :],
                    other=0.0,
                )
                qk = tl.dot(q2, k2, qk, out_dtype=tl.float32)
                k3 = tl.load(
                    kbase + 3 * QK_BDP + dk[:, None],
                    mask=valid_slot[None, :],
                    other=0.0,
                )
                qk = tl.dot(q3, k3, qk, out_dtype=tl.float32)
            kr = tl.load(kbase + DP + dr[:, None], mask=valid_slot[None, :], other=0.0)
            qk = tl.dot(qr, kr, qk, out_dtype=tl.float32)

            valid = real[:, None] & valid_slot[None, :] & (kpos[None, :] < ce[:, None])
            qk = tl.where(valid, qk * scale, float("-inf"))
            new_max = tl.maximum(max_log, tl.max(qk, axis=1))
            safe_max = tl.where(new_max == float("-inf"), 0.0, new_max)
            p = tl.math.exp(qk - safe_max[:, None])
            alpha = tl.math.exp(max_log - safe_max)
            z = z * alpha + tl.sum(p, axis=1)
            pb = p.to(tl.bfloat16)

            vbase = kv + slot[:, None] * stride_kvn
            v0 = tl.load(vbase + dv[None, :], mask=valid_slot[:, None], other=0.0)
            acc0 = tl.dot(pb, v0, acc0 * alpha[:, None], out_dtype=tl.float32)
            v1 = tl.load(
                vbase + PV_BDP + dv[None, :], mask=valid_slot[:, None], other=0.0
            )
            acc1 = tl.dot(pb, v1, acc1 * alpha[:, None], out_dtype=tl.float32)
            if PV_BDP == 128:
                v2 = tl.load(
                    vbase + 2 * PV_BDP + dv[None, :],
                    mask=valid_slot[:, None],
                    other=0.0,
                )
                acc2 = tl.dot(pb, v2, acc2 * alpha[:, None], out_dtype=tl.float32)
                v3 = tl.load(
                    vbase + 3 * PV_BDP + dv[None, :],
                    mask=valid_slot[:, None],
                    other=0.0,
                )
                acc3 = tl.dot(pb, v3, acc3 * alpha[:, None], out_dtype=tl.float32)
            max_log = new_max

    valid_row = real & (max_log != float("-inf"))
    raw_lse = max_log + tl.math.log(z)
    tl.store(
        mx + sq * stride_mxm + hi,
        tl.where(valid_row, max_log, float("-inf")),
        mask=real,
    )
    tl.store(
        lse + sq * stride_lsem + hi,
        tl.where(valid_row, raw_lse, float("inf")),
        mask=real,
    )
    s = tl.load(sink + hi, mask=real, other=0.0)
    norm = tl.maximum(max_log, s)
    a = tl.math.exp(max_log - norm)
    stable = a / (z * a + tl.math.exp(s - norm))
    stable = tl.where(s == float("inf"), 0.0, stable)
    legacy_d = tl.math.exp(raw_lse) + tl.math.exp(s)
    legacy = tl.math.exp(max_log) / legacy_d
    factor = tl.where((legacy_d > 0.0) & (legacy_d < float("inf")), legacy, stable)
    obase = out + sq[:, None] * stride_om + hi[:, None] * stride_oh + dv[None, :]
    tl.store(
        obase,
        tl.where(valid_row[:, None], acc0 * factor[:, None], 0.0).to(tl.bfloat16),
        mask=real[:, None],
    )
    tl.store(
        obase + PV_BDP,
        tl.where(valid_row[:, None], acc1 * factor[:, None], 0.0).to(tl.bfloat16),
        mask=real[:, None],
    )
    if PV_BDP == 128:
        tl.store(
            obase + 2 * PV_BDP,
            tl.where(valid_row[:, None], acc2 * factor[:, None], 0.0).to(tl.bfloat16),
            mask=real[:, None],
        )
        tl.store(
            obase + 3 * PV_BDP,
            tl.where(valid_row[:, None], acc3 * factor[:, None], 0.0).to(tl.bfloat16),
            mask=real[:, None],
        )


@triton.jit
def _mark(
    indices,
    table,
    requests,
    refs,
    words,
    physical,
    lengths,
    SQ,
    NREQ,
    NCOLS,
    NBLOCKS,
    WIDTH,
    HQ: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pack = tl.program_id(0)
    slot = tl.program_id(1)
    req = tl.load(requests + pack)
    query = tl.load(refs + pack * 32 + slot * HQ)
    if (query >= 0) & (query < SQ) & (req >= 0) & (req < NREQ):
        col = tl.arange(0, BLOCK)
        token = tl.load(indices + query * TOPK + col, mask=col < TOPK, other=-1)
        valid = (col < TOPK) & (token >= 0) & (token // 64 < NCOLS)
        # W2 counts valid logical addresses, then consumes that original prefix.
        length = tl.sum(valid.to(tl.int32), 0)
        tl.store(lengths + query, length)
        block = tl.load(
            table + req.to(tl.int64) * NCOLS + tl.maximum(token, 0) // 64,
            mask=valid,
            other=-1,
        )
        addr = block * 64 + token % 64
        keep = (
            valid
            & (col < length)
            & (addr >= 0)
            & (addr < NBLOCKS * 64)
            & (token < WIDTH)
        )
        tl.store(
            physical + query * TOPK + col, tl.where(keep, addr, -1), mask=col < TOPK
        )
        safe_token = tl.where(keep, token, 0)
        tl.atomic_or(
            words + pack * (WIDTH // 32) + safe_token // 32,
            1 << (safe_token % 32),
            mask=keep,
            sem="relaxed",
        )


@triton.jit
def _sum16(p):
    rows: tl.constexpr = p.shape[0]
    a, b = tl.split(tl.permute(tl.reshape(p, (rows, 2, 8)), (0, 2, 1)))
    c, d = tl.split(tl.permute(tl.reshape(a + b, (rows, 2, 4)), (0, 2, 1)))
    e, f = tl.split(tl.permute(tl.reshape(c + d, (rows, 2, 2)), (0, 2, 1)))
    g, h = tl.split(e + f)
    return g + h


@triton.jit
def _ordinal_pv(
    kv,
    indices,
    physical,
    lengths,
    refs,
    scores,
    sink,
    out,
    mx,
    lse,
    first_pack,
    SQ,
    WIDTH,
    HQ: tl.constexpr,
    TOPK: tl.constexpr,
):
    local_pack = tl.program_id(0)
    slot = tl.program_id(1)
    qi = tl.load(refs + (first_pack + local_pack) * 32 + slot * HQ)
    if (qi >= 0) & (qi < SQ):
        h = tl.arange(0, 16)
        lane = tl.arange(0, 16)
        d = tl.arange(0, 256)
        length = tl.load(lengths + qi)
        maximum = tl.full((16,), float("-inf"), tl.float32)
        denominator = tl.zeros((16,), tl.float32)
        a0 = tl.zeros((16, 256), tl.float32)
        a1 = tl.zeros((16, 256), tl.float32)
        base = (local_pack * 32 + slot * HQ + h[:, None]) * WIDTH
        for ck in range(tl.cdiv(length, 16)):
            ordinal = ck * 16 + lane
            addr = tl.load(
                physical + qi * TOPK + ordinal, mask=ordinal < length, other=-1
            )
            valid = addr >= 0
            token = tl.load(indices + qi * TOPK + ordinal, mask=valid, other=0)
            raw = tl.load(
                scores + base + token[None, :],
                mask=(h < HQ)[:, None] & valid[None, :],
                other=0.0,
            )
            qk = tl.where(valid[None, :], raw * 0.0625, float("-inf"))
            next_max = tl.maximum(maximum, tl.max(qk, 1))
            safe = tl.where(next_max == float("-inf"), 0.0, next_max)
            p = tl.math.exp(qk - safe[:, None])
            alpha = tl.math.exp(maximum - safe)
            denominator = tl.fma(denominator, alpha, _sum16(p))
            vp = kv + tl.maximum(addr, 0).to(tl.int64)[:, None] * 576 + d[None, :]
            value0 = tl.load(vp, mask=valid[:, None], other=0.0)
            value1 = tl.load(vp + 256, mask=valid[:, None], other=0.0)
            a0 = tl.dot(
                p.to(tl.bfloat16), value0, a0 * alpha[:, None], out_dtype=tl.float32
            )
            a1 = tl.dot(
                p.to(tl.bfloat16), value1, a1 * alpha[:, None], out_dtype=tl.float32
            )
            maximum = next_max
        live = maximum != float("-inf")
        logsum = maximum + tl.math.log(denominator)
        tl.store(mx + qi * HQ + h, maximum, mask=h < HQ)
        tl.store(lse + qi * HQ + h, tl.where(live, logsum, float("inf")), mask=h < HQ)
        s = tl.load(sink + h, mask=h < HQ, other=0.0)
        origin = tl.maximum(maximum, s)
        num = tl.math.exp(maximum - origin)
        stable = num / (denominator * num + tl.math.exp(s - origin))
        stable = tl.where(s == float("inf"), 0.0, stable)
        den = tl.math.exp(logsum) + tl.math.exp(s)
        factor = tl.where(
            (den > 0.0) & (den < float("inf")), tl.math.exp(maximum) / den, stable
        )
        op = out + (qi * HQ + h[:, None]) * 512 + d[None, :]
        tl.store(
            op,
            tl.where(live[:, None], a0 * factor[:, None], 0.0).to(tl.bfloat16),
            mask=(h < HQ)[:, None],
        )
        tl.store(
            op + 256,
            tl.where(live[:, None], a1 * factor[:, None], 0.0).to(tl.bfloat16),
            mask=(h < HQ)[:, None],
        )


@triton.jit
def _compact_page_qk(
    q,
    kv,
    table,
    requests,
    refs,
    words,
    scores,
    page_tiles,
    first_pack,
    SQ,
    NCOLS,
    WIDTH,
    HQ: tl.constexpr,
):
    page = tl.program_id(0)
    local_pack = tl.program_id(1)
    pack = first_pack + local_pack
    positions = tl.arange(0, 128)
    bits = tl.load(words + pack * (WIDTH // 32) + page * 4 + positions // 32).to(
        tl.uint32
    )
    selected = ((bits >> (positions % 32)) & 1) != 0
    n_selected = tl.sum(selected.to(tl.int32), 0)
    n_tiles = tl.cdiv(n_selected, 16)
    if n_selected > 0:
        # Select the sorted *spatial* columns for the QK dot. Every score is
        # stored under its original token ID so PV keeps the W2 ordinal order.
        if n_selected == 128:
            sorted_positions = positions
        else:
            sorted_positions = tl.sort(
                tl.where(selected, positions, 128), descending=False
            )
        h = tl.arange(0, 32)
        lane = tl.arange(0, 16)
        d = tl.arange(0, 256)
        dr = tl.arange(0, 64)
        req = tl.load(requests + pack)
        qi = tl.load(refs + pack * 32 + h)
        real = (qi >= 0) & (qi < SQ)
        qp = q + (tl.maximum(qi, 0).to(tl.int64) * HQ + h % HQ)[:, None] * 576
        q0 = tl.load(qp + d[None, :], mask=real[:, None], other=0.0)
        q1 = tl.load(qp + 256 + d[None, :], mask=real[:, None], other=0.0)
        qr = tl.load(qp + 512 + dr[None, :], mask=real[:, None], other=0.0)
        for tile in range(n_tiles):
            ordinal = tile * 16 + lane
            valid = ordinal < n_selected
            token = page * 128 + tl.gather(sorted_positions, ordinal, 0)
            block = tl.load(
                table + req.to(tl.int64) * NCOLS + token // 64, mask=valid, other=0
            )
            addr = block * 64 + token % 64
            kp = kv + addr.to(tl.int64)[None, :] * 576
            k0 = tl.load(kp + d[:, None], mask=valid[None, :], other=0.0)
            raw = tl.dot(q0, k0, out_dtype=tl.float32)
            k1 = tl.load(kp + 256 + d[:, None], mask=valid[None, :], other=0.0)
            raw = tl.dot(q1, k1, raw, out_dtype=tl.float32)
            kr = tl.load(kp + 512 + dr[:, None], mask=valid[None, :], other=0.0)
            raw = tl.dot(qr, kr, raw, out_dtype=tl.float32)
            dest = (local_pack * 32 + h[:, None]) * WIDTH + token[None, :]
            tl.store(scores + dest, raw, mask=real[:, None] & valid[None, :])
    tl.store(page_tiles + pack * (WIDTH // 128) + page, n_tiles)


@triton.jit
def _mark_counted_pages(
    indices,
    table,
    requests,
    refs,
    words,
    counts,
    lengths,
    first,
    SQ,
    NCOLS,
    NREQ,
    NBLOCKS,
    WIDTH: tl.constexpr,
    TOPK: tl.constexpr,
):
    local_pack = tl.program_id(0)
    slot = tl.program_id(1)
    pack = first + local_pack
    query = tl.load(refs + pack * 32 + slot * 8)
    req = tl.load(requests + pack)
    if (query >= 0) & (query < SQ) & (req >= 0) & (req < NREQ):
        col = tl.arange(0, TOPK)
        token = tl.load(indices + query * TOPK + col)
        valid = (token >= 0) & (token // 64 < NCOLS)
        prefix = tl.sum(valid.to(tl.int32), 0)
        tl.store(lengths + query, prefix)
        # The original implementation consumes the first count(valid) ordinal slots.
        block = tl.load(
            table + req.to(tl.int64) * NCOLS + tl.maximum(token, 0) // 64,
            mask=valid,
            other=-1,
        )
        keep = (
            valid & (col < prefix) & (token < WIDTH) & (block >= 0) & (block < NBLOCKS)
        )
        position = tl.where(keep, token, 0)
        tl.atomic_or(
            words + pack * (WIDTH // 32) + position // 32,
            1 << (position % 32),
            mask=keep,
            sem="relaxed",
        )
        tl.atomic_add(
            counts + (local_pack * 4 + slot) * WIDTH + position,
            1,
            mask=keep,
            sem="relaxed",
        )


@triton.jit
def _spatial_pv(
    kv,
    table,
    requests,
    refs,
    counts,
    scores,
    sink,
    out,
    maxima,
    lses,
    first,
    SQ,
    NCOLS,
    NBLOCKS,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    FEATURES: tl.constexpr,
):
    local_pack = tl.program_id(0)
    feature = tl.program_id(1)
    pack = local_pack + first
    h = tl.arange(0, 32)
    col = tl.arange(0, TILE)
    d = feature * FEATURES + tl.arange(0, FEATURES)
    req = tl.load(requests + pack)
    qi = tl.load(refs + pack * 32 + h)
    real = (qi >= 0) & (qi < SQ)
    acc = tl.full((32, FEATURES), 0, tl.float32)
    m = tl.full((32,), -float("inf"), tl.float32)
    den = tl.full((32,), 0, tl.float32)
    for t in range(WIDTH // TILE):
        token = t * TILE + col
        hits = tl.load(
            counts + ((local_pack * 4 + h // 8) * WIDTH)[:, None] + token[None, :]
        )
        if tl.sum(tl.sum(hits, 1), 0) != 0:
            block = tl.load(
                table + req * NCOLS + token // 64, mask=token // 64 < NCOLS, other=-1
            )
            addr = block * 64 + token % 64
            live = (block >= 0) & (block < NBLOCKS)
            active = (hits > 0) & real[:, None] & live[None, :]
            raw = tl.load(
                scores + ((local_pack * 32 + h) * WIDTH)[:, None] + token[None, :],
                mask=active,
                other=0,
            )
            z = tl.where(active, raw * 0.0625, -float("inf"))
            m1 = tl.maximum(m, tl.max(z, 1))
            center = tl.where(m1 == -float("inf"), 0.0, m1)
            w = tl.exp(z - center[:, None]) * hits.to(tl.float32)
            scale = tl.exp(m - center)
            den = den * scale + tl.sum(w, 1)
            v = tl.load(
                kv + tl.maximum(addr, 0).to(tl.int64)[:, None] * 576 + d[None, :],
                mask=live[:, None],
                other=0,
            )
            acc = tl.dot(
                w.to(tl.bfloat16), v, acc * scale[:, None], out_dtype=tl.float32
            )
            m = m1
    has = m != -float("inf")
    logsum = m + tl.log(den)
    if feature == 0:
        tl.store(maxima + qi * 8 + h % 8, m, mask=real)
        tl.store(lses + qi * 8 + h % 8, tl.where(has, logsum, float("inf")), mask=real)
    s = tl.load(sink + h % 8)
    common = tl.maximum(s, m)
    weight = tl.exp(m - common)
    factor = tl.where(
        s == float("inf"), 0.0, weight / (den * weight + tl.exp(s - common))
    )
    tl.store(
        out + ((qi * 8 + h % 8) * 512)[:, None] + d[None, :],
        tl.where(has[:, None], acc * factor[:, None], 0),
        mask=real[:, None],
    )


@triton.jit
def _translate_topk_slots(
    Indices,
    Table,
    Requests,
    Refs,
    Physical,
    Lengths,
    rows,
    first,
    nreq,
    ncols,
    nblocks,
    width,
    TOPK: tl.constexpr,
):
    pack = tl.program_id(0)
    slot = tl.program_id(1)
    row = tl.load(Refs + pack * 32 + slot * 8)
    req = tl.load(Requests + pack)
    if (row >= first) & (row < rows) & (req >= 0) & (req < nreq):
        ordinal = tl.arange(0, TOPK)
        token = tl.load(Indices + row * TOPK + ordinal)
        logical = (token >= 0) & (token // 64 < ncols)
        # The frozen converter counts valid logical entries, then consumes that
        # many slots in original order. Holes and duplicate slots are retained.
        length = tl.sum(logical.to(tl.int32), 0)
        tl.store(Lengths + row, length)
        block = tl.load(
            Table + req.to(tl.int64) * ncols + tl.maximum(token, 0) // 64,
            mask=logical,
            other=-1,
        )
        address = block * 64 + token % 64
        keep = (
            logical
            & (ordinal < length)
            & (token < width)
            & (address >= 0)
            & (address < nblocks * 64)
        )
        tl.store(Physical + row * TOPK + ordinal, tl.where(keep, address, -1))


@triton.jit
def _merge_prefill_tiles(
    Partial, Stats, Sink, Out, Maximum, Lse, PARTS: tl.constexpr, WIDTH: tl.constexpr
):
    col = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
    head = tl.program_id(1)
    row = tl.program_id(2)
    part = tl.arange(0, PARTS)
    offset = (row * PARTS + part) * 8 + head
    maxima = tl.load(Stats + offset * 2)
    sums = tl.load(Stats + offset * 2 + 1)
    high = tl.max(maxima, 0)
    active = high != -float("inf")
    anchor = tl.where(active, high, 0.0)
    coeff = tl.exp(maxima - anchor)
    denom = tl.sum(coeff * sums, 0)
    value = tl.load(
        Partial + offset[:, None] * 512 + col[None, :], sums[:, None] > 0, 0.0
    )
    acc = tl.sum(value * coeff[:, None], 0)
    sink = tl.load(Sink + head)
    origin = tl.maximum(anchor, sink)
    num = tl.exp(anchor - origin)
    stable = num / (denom * num + tl.exp(sink - origin))
    lse = high + tl.log(denom)
    # Match the original prefill path's ordinary rounding and its stable
    # fallback for extreme logits. Both prefill auxiliary outputs use ln.
    norm = tl.exp(lse) + tl.exp(sink)
    factor = tl.where((norm > 0.0) & (norm < float("inf")), tl.exp(high) / norm, stable)
    result = tl.where(active & (sink != float("inf")), acc * factor, 0.0)
    index = row * 8 + head
    tl.store(Out + index * 512 + col, result.to(tl.bfloat16))
    if tl.program_id(0) == 0:
        tl.store(Maximum + index, high)
        tl.store(Lse + index, tl.where(active, lse, float("inf")))


def prepare_step(metadata, common):
    """Called once per metadata build. Decode-only graphs need no pack data."""
    from .plan import plan_prefill

    table = metadata.block_table
    if (
        metadata.max_query_len <= 1
        or metadata.block_size != 64
        or metadata.topk_tokens != 2048
        or not common.causal
        or table.ndim != 2
        or not table.is_cuda
        or table.dtype != torch.int32
    ):
        return None
    starts = common.query_start_loc_cpu
    bounds = common.seq_lens_cpu_upper_bound
    if (
        bounds is None
        or starts.device.type != "cpu"
        or bounds.device.type != "cpu"
        or starts.numel() != metadata.num_reqs + 1
        or bounds.numel() < metadata.num_reqs
        or table.shape[0] < metadata.num_reqs
    ):
        return None
    plan = plan_prefill(
        starts.tolist(),
        bounds[: metadata.num_reqs].tolist(),
        metadata.num_actual_tokens,
        table.shape[1],
    )
    if plan is None:
        return None

    def upload(values):
        return torch.tensor(values, dtype=torch.int32, device=table.device)

    end = None
    if plan.path == "causal":
        # Use actual device lengths, not the scheduler's CPU upper bounds.
        req = metadata.req_id_per_token.long()
        pos = torch.arange(plan.rows, dtype=torch.int32, device=table.device)
        end = (common.seq_lens[req] + pos + 1 - metadata.query_start_loc[req + 1]).int()
    return plan, table.contiguous(), upload(plan.requests), upload(plan.refs), end


def run_prefill(step, q, kv, indices, sink, scale, decode_prefix):
    """Return None for incompatible layouts, before writing any output."""
    plan, table, req, refs, end = step
    rows, width, prefix = plan.rows, plan.width, plan.decode
    if (
        q.shape != (rows, 8, 576)
        or kv.shape[-1] != 576
        or not kv.numel()
        or kv.numel() % (64 * 576)
        or indices.shape != (rows, 2048)
        or sink is None
        or sink.shape != (8,)
        or q.dtype != torch.bfloat16
        or kv.dtype != q.dtype
        or sink.dtype != torch.float32
        or indices.dtype != torch.int32
        or scale != 0.0625
        or not q.is_cuda
        or any(
            t.device != q.device or not t.is_contiguous()
            for t in (q, kv, indices, sink, table, req, refs)
        )
    ):
        return None

    out = q.new_empty((rows, 8, 512))
    mx = sink.new_empty((rows, 8))
    lse = torch.empty_like(mx)
    packs, blocks = req.numel(), kv.numel() // (64 * 576)
    nreq, cols = table.shape
    if prefix:
        out[:prefix].copy_(decode_prefix(prefix))
    if plan.path == "causal":
        _qpack_causal[(packs,)](
            q,
            kv,
            table,
            req,
            refs,
            end,
            sink,
            scale,
            out,
            mx,
            lse,
            q.stride(0),
            q.stride(1),
            576,
            out.stride(0),
            out.stride(1),
            mx.stride(0),
            lse.stride(0),
            rows,
            nreq,
            blocks,
            cols,
            BLK=64,
            PAGE=128,
            BH=32,
            BK=16,
            QK_BDP=256,
            PV_BDP=256,
            HQ=8,
            num_warps=2,
            num_stages=1,
        )
        return out

    if plan.path == "union":
        from .workspace import union_workspace

        lengths, words, physical, scores, tiles = union_workspace(
            rows, packs, width, q.device
        )
        # Prefix rows were handled by decode_prefix. Only pack members from
        # the prefill suffix write the bitmap and replay the original TopK order.
        _mark[(packs, 4)](
            indices,
            table,
            req,
            refs,
            words,
            physical,
            lengths,
            rows,
            nreq,
            cols,
            blocks,
            width,
            HQ=8,
            TOPK=2048,
            BLOCK=2048,
            num_warps=4,
            num_stages=1,
        )
        wave = scores.shape[0]
        for first in range(0, packs, wave):
            count = min(wave, packs - first)
            _compact_page_qk[(width // 128, count)](
                q,
                kv,
                table,
                req,
                refs,
                words,
                scores,
                tiles,
                first,
                rows,
                cols,
                width,
                HQ=8,
                num_warps=2,
                num_stages=1,
            )
            _ordinal_pv[(count, 4)](
                kv,
                indices,
                physical,
                lengths,
                refs,
                scores,
                sink,
                out,
                mx,
                lse,
                first,
                rows,
                width,
                HQ=8,
                TOPK=2048,
                num_warps=2,
                num_stages=1,
            )
        return out

    if plan.path == "spatial":
        from .workspace import spatial_workspace

        lengths, words, counts, scores, tiles = spatial_workspace(
            rows, packs, width, q.device
        )
        wave = counts.shape[0]
        for first in range(0, packs, wave):
            count = min(wave, packs - first)
            # The last wave can be shorter. Only its active rows are read.
            counts[:count].zero_()
            _mark_counted_pages[(count, 4)](
                indices,
                table,
                req,
                refs,
                words,
                counts,
                lengths,
                first,
                rows,
                cols,
                nreq,
                blocks,
                width,
                2048,
                num_warps=4,
                num_stages=1,
            )
            _compact_page_qk[(width // 128, count)](
                q,
                kv,
                table,
                req,
                refs,
                words,
                scores,
                tiles,
                first,
                rows,
                cols,
                width,
                HQ=8,
                num_warps=2,
                num_stages=1,
            )
            _spatial_pv[(count, 4)](
                kv,
                table,
                req,
                refs,
                counts,
                scores,
                sink,
                out,
                mx,
                lse,
                first,
                rows,
                cols,
                blocks,
                width,
                64,
                128,
                num_warps=4,
                num_stages=1,
            )
        return out

    from .workspace import direct_workspace

    physical, lengths, partial, stats = direct_workspace(rows, rows - prefix, q.device)
    wave = partial.shape[0]
    _translate_topk_slots[(packs, 4)](
        indices,
        table,
        req,
        refs,
        physical,
        lengths,
        rows,
        prefix,
        nreq,
        cols,
        blocks,
        width,
        2048,
        num_warps=4,
        num_stages=1,
    )
    for first in range(prefix, rows, wave):
        last = min(rows, first + wave)
        part = slice(first, last)
        hy4_hq8_chunked_partial[(32, last - first)](
            q[part],
            kv,
            physical[part],
            lengths[part],
            partial,
            stats,
            blocks * 64,
            scale,
            64,
            128,
            True,
            num_warps=4,
            num_stages=1,
        )
        _merge_prefill_tiles[(4, 8, last - first)](
            partial,
            stats,
            sink,
            out[part],
            mx[part],
            lse[part],
            32,
            128,
            num_warps=4,
            num_stages=1,
        )
    return out
