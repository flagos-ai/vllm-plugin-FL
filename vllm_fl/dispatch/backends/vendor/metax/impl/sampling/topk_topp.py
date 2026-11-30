# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BAAI. All rights reserved.
"""Sort-free top-k / top-p logits masking for MetaX, in Triton.

vLLM's PyTorch fallback (`apply_top_k_top_p_pytorch`) sorts the whole vocabulary per row,
applies the masks on the sorted copy and scatters it back. With a 130k-token vocabulary
and 64 decode rows this costs ~9 ms with vendor sort and ~28 ms when FlagGems' sort is
active, i.e. more than the model forward itself.

Top-p and top-k only need one threshold per row: the kept set is {x_i >= tau}. We find
tau without sorting:

  1. one pass: row max m and finite min;
  2. top-k (if any): NC-ary bisection on the value range using element counts
     c(t) = #{x >= t}; keep the largest t with c(t) >= k;
  3. top-p (if any): NC-ary bisection using probability mass f(t) = sum_{x >= t} exp(x - m)
     restricted to the top-k set; keep the largest t with f(t) >= p * f(tau_k);
  4. one pass writes -inf where x < tau.

Each bisection pass evaluates NC candidate thresholds at once, shrinking the interval by
NC + 1, so ROUNDS passes reach a width far below fp32 resolution. The kept set equals the
one produced by sorting, except that ties exactly at the boundary are all kept (the sort
keeps an arbitrary subset of them).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _masked_count_mass(x_ptr, V, lo_ref, t, m, BLOCK: tl.constexpr, NC: tl.constexpr,
                       USE_MASS: tl.constexpr):
    """For NC thresholds t (vector), return sum over x >= max(t_j, lo_ref) of exp(x-m) or 1."""
    # Accumulate per lane and reduce once after the loop: a cross-thread reduction per
    # block dominated the runtime (~2.5 us per 1024 elements).
    acc = tl.zeros((BLOCK, NC), dtype=tl.float32)
    for off in range(0, V, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + idx, mask=idx < V, other=float("-inf"))
        if USE_MASS:
            w = tl.exp(x - m)
        else:
            w = tl.where(x > float("-inf"), 1.0, 0.0)
        w = tl.where(x >= lo_ref, w, 0.0)
        hit = x[:, None] >= t[None, :]
        acc += tl.where(hit, w[:, None], 0.0)
    return tl.sum(acc, axis=0)


@triton.jit
def _bisect(x_ptr, V, lo, hi, lo_ref, target, m, BLOCK: tl.constexpr, NC: tl.constexpr,
            ROUNDS: tl.constexpr, USE_MASS: tl.constexpr):
    """Largest t in [lo, hi) with F(t) >= target, given F(lo) >= target > F(hi).

    F is non-increasing in t. Each round tests NC interior points at once.
    """
    jj = tl.arange(0, NC)
    for _ in range(ROUNDS):
        step = (hi - lo) / (NC + 1)
        t = lo + step * (jj + 1).to(tl.float32)
        F = _masked_count_mass(x_ptr, V, lo_ref, t, m, BLOCK, NC, USE_MASS)
        best = tl.max(tl.where(F >= target, jj, -1), axis=0)
        t_best = tl.max(tl.where(jj == best, t, float("-inf")), axis=0)
        t_next = tl.max(tl.where(jj == best + 1, t, float("-inf")), axis=0)
        lo = tl.where(best >= 0, t_best, lo)
        hi = tl.where(best == NC - 1, hi, t_next)
    return lo


@triton.jit
def _topk_topp_mask_kernel(logits_ptr, stride_row, V, k_ptr, p_ptr,
                           HAS_K: tl.constexpr, HAS_P: tl.constexpr,
                           BLOCK: tl.constexpr, NC: tl.constexpr, ROUNDS: tl.constexpr):
    row = tl.program_id(0)
    x_ptr = logits_ptr + row.to(tl.int64) * stride_row

    # pass 1: row max and finite min
    vmax = tl.full((BLOCK,), float("-inf"), tl.float32)
    vmin = tl.full((BLOCK,), float("inf"), tl.float32)
    for off in range(0, V, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + idx, mask=idx < V, other=float("-inf"))
        vmax = tl.maximum(vmax, x)
        vmin = tl.minimum(vmin, tl.where(x > float("-inf"), x, float("inf")))
    m = tl.max(vmax, axis=0)
    mn = tl.min(vmin, axis=0)

    tau = mn  # keep everything finite by default
    if HAS_K:
        k = tl.load(k_ptr + row).to(tl.float32)
        n_finite = _masked_count_mass(x_ptr, V, mn, tl.full((NC,), 0.0, tl.float32) + mn, m,
                                      BLOCK, NC, False)
        n_finite = tl.max(n_finite, axis=0)
        if k < n_finite:
            # count(x >= m) >= 1 always; need the largest t with count(t) >= k
            ones_at_max = tl.max(_masked_count_mass(x_ptr, V, mn,
                                                    tl.full((NC,), 0.0, tl.float32) + m, m,
                                                    BLOCK, NC, False), axis=0)
            if ones_at_max >= k:
                tau = m
            else:
                tau = _bisect(x_ptr, V, mn, m, mn, k, m, BLOCK, NC, ROUNDS, False)
    if HAS_P:
        p = tl.load(p_ptr + row).to(tl.float32)
        if p < 1.0:
            mass_k = tl.max(_masked_count_mass(x_ptr, V, tau,
                                               tl.full((NC,), 0.0, tl.float32) + tau, m,
                                               BLOCK, NC, True), axis=0)
            target = p * mass_k
            mass_at_max = tl.max(_masked_count_mass(x_ptr, V, tau,
                                                    tl.full((NC,), 0.0, tl.float32) + m, m,
                                                    BLOCK, NC, True), axis=0)
            if mass_at_max >= target:
                tau = m
            elif tau < m:
                tau = _bisect(x_ptr, V, tau, m, tau, target, m, BLOCK, NC, ROUNDS, True)

    # final pass: mask in place
    for off in range(0, V, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        msk = idx < V
        x = tl.load(x_ptr + idx, mask=msk, other=float("-inf"))
        tl.store(x_ptr + idx, tl.where(x >= tau, x, float("-inf")), mask=msk)


BLOCK_SIZE = 1024
NUM_WARPS = 8


def apply_top_k_top_p_triton_sortfree(logits: torch.Tensor, k: torch.Tensor | None,
                                      p: torch.Tensor | None) -> torch.Tensor:
    """In-place top-k/top-p masking; same contract as vLLM's apply_top_k_top_p."""
    if k is None and p is None:
        return logits
    assert logits.dim() == 2 and logits.dtype == torch.float32
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    B, V = logits.shape
    _topk_topp_mask_kernel[(B,)](
        logits, logits.stride(0), V,
        k if k is not None else logits, p if p is not None else logits,
        HAS_K=k is not None, HAS_P=p is not None,
        BLOCK=BLOCK_SIZE, NC=16, ROUNDS=8, num_warps=NUM_WARPS)
    return logits


# ---------------------------------------------------------------------------
# Row-parallel top-p (no top-k): one row is split over C programs so a decode batch fills
# the GPU. The single-program kernel above is latency bound (~2 GB/s per row). Partial
# sums go through float atomics into small per-round buffers; each round's interval is
# re-derived from the previous round's buffer by every program, so no extra sync kernel
# is needed between rounds.
# ---------------------------------------------------------------------------
@triton.jit
def _tp_stats_kernel(x_ptr, stride_row, V, CHUNK, mm_ptr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1)
    base = x_ptr + row.to(tl.int64) * stride_row
    vmax = tl.full((BLOCK,), float("-inf"), tl.float32)
    vmin = tl.full((BLOCK,), float("inf"), tl.float32)
    start = c * CHUNK
    for off in range(start, start + CHUNK, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        x = tl.load(base + idx, mask=idx < V, other=float("-inf"))
        vmax = tl.maximum(vmax, x)
        vmin = tl.minimum(vmin, tl.where(x > float("-inf"), x, float("inf")))
    tl.atomic_max(mm_ptr + row * 2, tl.max(vmax, axis=0))
    tl.atomic_min(mm_ptr + row * 2 + 1, tl.min(vmin, axis=0))


@triton.jit
def _tp_round_kernel(x_ptr, stride_row, V, CHUNK, r, mm_ptr, tot_ptr, p_ptr, F_ptr, lohi_ptr,
                     B, seed, outv_ptr, outi_ptr, NCHUNK,
                     BLOCK: tl.constexpr, NC: tl.constexpr, FIRST: tl.constexpr,
                     FINAL: tl.constexpr, SAMPLE: tl.constexpr):
    """Round r: derive [lo, hi) from round r-1, then accumulate F(t_j) for this round.

    FIRST: r == 0, interval = [min, max] and also accumulates the total mass.
    FINAL: no accumulation; derive tau and write the mask for this chunk.
    FINAL + SAMPLE: instead of writing the mask, sample within this chunk by an exponential
        race over the kept tokens: argmax_i x_i - log(E_i), E_i ~ Exp(1), which is the same
        rule as vLLM's argmax(probs / E). Writes this chunk's best (score, index).
    """
    row = tl.program_id(0)
    c = tl.program_id(1)
    jj = tl.arange(0, NC)
    m = tl.load(mm_ptr + row * 2)
    mn = tl.load(mm_ptr + row * 2 + 1)
    p = tl.load(p_ptr + row).to(tl.float32)
    base = x_ptr + row.to(tl.int64) * stride_row
    start = c * CHUNK

    if FIRST:
        lo = mn
        hi = m
    else:
        total = tl.load(tot_ptr + row)
        target = p * total
        plo = tl.load(lohi_ptr + ((r - 1) * B + row) * 2)
        phi = tl.load(lohi_ptr + ((r - 1) * B + row) * 2 + 1)
        pstep = (phi - plo) / (NC + 1)
        pt = plo + pstep * (jj + 1).to(tl.float32)
        Fp = tl.load(F_ptr + ((r - 1) * B + row) * NC + jj)
        best = tl.max(tl.where(Fp >= target, jj, -1), axis=0)
        t_best = tl.max(tl.where(jj == best, pt, float("-inf")), axis=0)
        t_next = tl.max(tl.where(jj == best + 1, pt, float("-inf")), axis=0)
        lo = tl.where(best >= 0, t_best, plo)
        hi = tl.where(best == NC - 1, phi, t_next)

    if FINAL:
        total = tl.load(tot_ptr + row)
        at_max = tl.load(tot_ptr + B + row)  # mass of tokens equal to the max (exp(0) each)
        tau = lo
        tau = tl.where(at_max >= p * total, m, tau)
        tau = tl.where(p >= 1.0, float("-inf"), tau)
        if SAMPLE:
            best_v = tl.full((BLOCK,), float("-inf"), tl.float32)
            best_i = tl.zeros((BLOCK,), tl.int32)
            for off in range(start, start + CHUNK, BLOCK):
                idx = off + tl.arange(0, BLOCK)
                msk = idx < V
                x = tl.load(base + idx, mask=msk, other=float("-inf"))
                u = tl.maximum(tl.rand(seed, row * V + idx), 1.0e-30)  # U(0, 1), Philox
                e = -tl.log(u)                             # E ~ Exp(1)
                score = tl.where(msk & (x >= tau), x - tl.log(e), float("-inf"))
                upd = score > best_v
                best_v = tl.where(upd, score, best_v)
                best_i = tl.where(upd, idx, best_i)
            v = tl.max(best_v, axis=0)
            i = tl.min(tl.where(best_v == v, best_i, V), axis=0)  # ties -> lowest index
            tl.store(outv_ptr + row * NCHUNK + c, v)
            tl.store(outi_ptr + row * NCHUNK + c, i)
        else:
            for off in range(start, start + CHUNK, BLOCK):
                idx = off + tl.arange(0, BLOCK)
                msk = idx < V
                x = tl.load(base + idx, mask=msk, other=float("-inf"))
                tl.store(base + idx, tl.where(x >= tau, x, float("-inf")), mask=msk)
    else:
        if c == 0:
            tl.store(lohi_ptr + (r * B + row) * 2, lo)
            tl.store(lohi_ptr + (r * B + row) * 2 + 1, hi)
        step = (hi - lo) / (NC + 1)
        t = lo + step * (jj + 1).to(tl.float32)
        acc = tl.zeros((BLOCK, NC), dtype=tl.float32)
        tot = tl.zeros((BLOCK,), dtype=tl.float32)
        atm = tl.zeros((BLOCK,), dtype=tl.float32)
        for off in range(start, start + CHUNK, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            x = tl.load(base + idx, mask=idx < V, other=float("-inf"))
            w = tl.exp(x - m)
            acc += tl.where(x[:, None] >= t[None, :], w[:, None], 0.0)
            if FIRST:
                tot += w
                atm += tl.where(x >= m, 1.0, 0.0)
        tl.atomic_add(F_ptr + (r * B + row) * NC + jj, tl.sum(acc, axis=0))
        if FIRST:
            tl.atomic_add(tot_ptr + row, tl.sum(tot, axis=0))
            tl.atomic_add(tot_ptr + B + row, tl.sum(atm, axis=0))


@triton.jit
def _tp_sample_reduce_kernel(outv_ptr, outi_ptr, out_ptr, NCHUNK, CP: tl.constexpr):
    row = tl.program_id(0)
    cc = tl.arange(0, CP)
    v = tl.load(outv_ptr + row * NCHUNK + cc, mask=cc < NCHUNK, other=float("-inf"))
    i = tl.load(outi_ptr + row * NCHUNK + cc, mask=cc < NCHUNK, other=2147483647)
    best = tl.max(v, axis=0)
    tl.store(out_ptr + row, tl.min(tl.where(v == best, i, 2147483647), axis=0).to(tl.int64))


TP_BLOCK = 512
TP_NUM_WARPS = 4
TP_CHUNKS = 16
TP_ROUNDS = 13
TP_NC = 4


def _top_p_rounds(logits: torch.Tensor, p: torch.Tensor):
    assert logits.dim() == 2 and logits.dtype == torch.float32 and logits.stride(1) == 1
    B, V = logits.shape
    chunk = triton.cdiv(triton.cdiv(V, TP_CHUNKS), TP_BLOCK) * TP_BLOCK
    C = triton.cdiv(V, chunk)
    dev = logits.device
    mm = torch.empty((B, 2), device=dev, dtype=torch.float32)
    mm[:, 0] = float("-inf")
    mm[:, 1] = float("inf")
    tot = torch.zeros((2, B), device=dev, dtype=torch.float32)
    F = torch.zeros((TP_ROUNDS, B, TP_NC), device=dev, dtype=torch.float32)
    lohi = torch.empty((TP_ROUNDS, B, 2), device=dev, dtype=torch.float32)
    grid = (B, C)
    _tp_stats_kernel[grid](logits, logits.stride(0), V, chunk, mm, BLOCK=TP_BLOCK,
                           num_warps=TP_NUM_WARPS)
    for r in range(TP_ROUNDS):
        _tp_round_kernel[grid](logits, logits.stride(0), V, chunk, r, mm, tot, p, F, lohi, B,
                               0, mm, mm, C,
                               BLOCK=TP_BLOCK, NC=TP_NC, FIRST=(r == 0), FINAL=False,
                               SAMPLE=False, num_warps=TP_NUM_WARPS)
    return B, V, chunk, C, grid, mm, tot, F, lohi


def apply_top_p_triton_rowparallel(logits: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """In-place top-p masking (no top-k); rows split over TP_CHUNKS programs."""
    B, V, chunk, C, grid, mm, tot, F, lohi = _top_p_rounds(logits, p)
    _tp_round_kernel[grid](logits, logits.stride(0), V, chunk, TP_ROUNDS, mm, tot, p, F, lohi, B,
                           0, mm, mm, C,
                           BLOCK=TP_BLOCK, NC=TP_NC, FIRST=False, FINAL=True, SAMPLE=False,
                           num_warps=TP_NUM_WARPS)
    return logits


def sample_top_p_triton(logits: torch.Tensor, p: torch.Tensor, seed: int) -> torch.Tensor:
    """Top-p sampling without writing masked logits / probs: returns int64 token ids [B].

    Same distribution as vLLM's apply_top_k_top_p + softmax + random_sample (exponential
    race restricted to the nucleus), but with Triton's Philox random stream, so individual
    draws differ (as with vLLM's FlashInfer sampler).
    """
    B, V, chunk, C, grid, mm, tot, F, lohi = _top_p_rounds(logits, p)
    outv = torch.empty((B, C), device=logits.device, dtype=torch.float32)
    outi = torch.empty((B, C), device=logits.device, dtype=torch.int32)
    _tp_round_kernel[grid](logits, logits.stride(0), V, chunk, TP_ROUNDS, mm, tot, p, F, lohi, B,
                           seed, outv, outi, C,
                           BLOCK=TP_BLOCK, NC=TP_NC, FIRST=False, FINAL=True, SAMPLE=True,
                           num_warps=TP_NUM_WARPS)
    out = torch.empty((B,), device=logits.device, dtype=torch.int64)
    _tp_sample_reduce_kernel[(B,)](outv, outi, out, C, CP=triton.next_power_of_2(C), num_warps=1)
    return out


def apply_top_k_top_p_metax(logits: torch.Tensor, k: torch.Tensor | None,
                            p: torch.Tensor | None) -> torch.Tensor:
    """Drop-in for vLLM's apply_top_k_top_p on MetaX."""
    if k is None and p is None:
        return logits
    if (k is None and logits.dim() == 2 and logits.dtype == torch.float32
            and logits.stride(1) == 1 and logits.is_cuda):
        return apply_top_p_triton_rowparallel(logits, p)
    return apply_top_k_top_p_triton_sortfree(logits, k, p)

# ===========================================================================
# MX-S1 (C500): sampler sections ported from the Iluvatar backend (astra S16-S18). On the C500 the same
# kernels draw ids identical to the E9 2-D kernel and the bf16 NC 4 / 8 path with the table below is
# 1.12-1.35x faster than E9 incl. its fp32 conversion + T=1 division (sampler_mx sweep: B=64 959 -> 790 us).
# VLLM_FL_METAX_TP1D / _TP1D_NC / _TP1D_BF16 = 0 restore the E9 kernels. Comments below are the originals.
# ===========================================================================

# ---------------------------------------------------------------------------
# ASTRA-S16: on by default (VLLM_FL_METAX_TP1D=0 disables) round kernel with 1-D accumulators for the fused top-p
# sampling path. Same algorithm, buffers, thresholds (t_j = lo + step * (j + 1)), Philox stream and tie rule as
# _tp_round_kernel; only the inner loop differs: the NC = 16 thresholds are scalars with 16 explicit [BLOCK]
# accumulators (generated code) instead of one [BLOCK, NC] compare/select tensor, which is 1.2-2.8x faster on
# BI-V150 (sampling_tp_20261101). Launch parameters come from a per-row-count table; all table configurations
# are compiled on the first call so serving never pays a JIT stall. The masking path is unchanged.
# ---------------------------------------------------------------------------
import os as _os

_TP1D_ON = _os.environ.get("VLLM_FL_METAX_TP1D", "1") == "1"
# (max rows, BLOCK, chunks per row), num_warps 4; rows beyond the last cap use the last entry
_TP1D_TABLE = ((1, 1024, 64), (2, 1024, 64), (4, 1024, 32), (8, 1024, 16), (16, 1024, 8), (24, 256, 8),
               (32, 256, 8), (40, 256, 8), (48, 256, 8), (56, 256, 8), (64, 256, 4), (96, 256, 4),
               (128, 256, 2), (256, 256, 2))
_TP1D_WARPS = 4
_TP1D_WARMED = set()


def _tp1d_config(B):
    for cap, block, chunks in _TP1D_TABLE:
        if B <= cap:
            return block, chunks
    return _TP1D_TABLE[-1][1], _TP1D_TABLE[-1][2]


@triton.jit(do_not_specialize=["CHUNK"])
def _tp1d_stats_kernel(x_ptr, stride_row, V, CHUNK, mm_ptr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1)
    base = x_ptr + row.to(tl.int64) * stride_row
    vmax = tl.full((BLOCK,), float("-inf"), tl.float32)
    vmin = tl.full((BLOCK,), float("inf"), tl.float32)
    start = c * CHUNK
    for off in range(start, start + CHUNK, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        x = tl.load(base + idx, mask=idx < V, other=float("-inf"))
        vmax = tl.maximum(vmax, x)
        vmin = tl.minimum(vmin, tl.where(x > float("-inf"), x, float("inf")))
    tl.atomic_max(mm_ptr + row * 2, tl.max(vmax, axis=0))
    tl.atomic_min(mm_ptr + row * 2 + 1, tl.min(vmin, axis=0))


@triton.jit(do_not_specialize=["CHUNK", "r", "B", "seed", "NCHUNK"])
def _tp1d_round_kernel(x_ptr, stride_row, V, CHUNK, r, mm_ptr, tot_ptr, p_ptr, F_ptr, lohi_ptr,
                       B, seed, outv_ptr, outi_ptr, NCHUNK,
                       BLOCK: tl.constexpr, NC: tl.constexpr, FIRST: tl.constexpr, FINAL: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1)
    jj = tl.arange(0, NC)
    m = tl.load(mm_ptr + row * 2)
    mn = tl.load(mm_ptr + row * 2 + 1)
    p = tl.load(p_ptr + row).to(tl.float32)
    base = x_ptr + row.to(tl.int64) * stride_row
    start = c * CHUNK
    if FIRST:
        lo = mn
        hi = m
    else:
        total = tl.load(tot_ptr + row)
        target = p * total
        plo = tl.load(lohi_ptr + ((r - 1) * B + row) * 2)
        phi = tl.load(lohi_ptr + ((r - 1) * B + row) * 2 + 1)
        pstep = (phi - plo) / (NC + 1)
        pt = plo + pstep * (jj + 1).to(tl.float32)
        Fp = tl.load(F_ptr + ((r - 1) * B + row) * NC + jj)
        best = tl.max(tl.where(Fp >= target, jj, -1), axis=0)
        t_best = tl.max(tl.where(jj == best, pt, float("-inf")), axis=0)
        t_next = tl.max(tl.where(jj == best + 1, pt, float("-inf")), axis=0)
        lo = tl.where(best >= 0, t_best, plo)
        hi = tl.where(best == NC - 1, phi, t_next)
    if FINAL:
        total = tl.load(tot_ptr + row)
        at_max = tl.load(tot_ptr + B + row)
        tau = lo
        tau = tl.where(at_max >= p * total, m, tau)
        tau = tl.where(p >= 1.0, float("-inf"), tau)
        best_v = tl.full((BLOCK,), float("-inf"), tl.float32)
        best_i = tl.zeros((BLOCK,), tl.int32)
        for off in range(start, start + CHUNK, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            msk = idx < V
            x = tl.load(base + idx, mask=msk, other=float("-inf"))
            u = tl.maximum(tl.rand(seed, row * V + idx), 1.0e-30)
            e = -tl.log(u)
            score = tl.where(msk & (x >= tau), x - tl.log(e), float("-inf"))
            upd = score > best_v
            best_v = tl.where(upd, score, best_v)
            best_i = tl.where(upd, idx, best_i)
        v = tl.max(best_v, axis=0)
        i = tl.min(tl.where(best_v == v, best_i, V), axis=0)
        tl.store(outv_ptr + row * NCHUNK + c, v)
        tl.store(outi_ptr + row * NCHUNK + c, i)
    else:
        if c == 0:
            tl.store(lohi_ptr + (r * B + row) * 2, lo)
            tl.store(lohi_ptr + (r * B + row) * 2 + 1, hi)
        step = (hi - lo) / (NC + 1)
        t0 = lo + step * 1.0
        t1 = lo + step * 2.0
        t2 = lo + step * 3.0
        t3 = lo + step * 4.0
        t4 = lo + step * 5.0
        t5 = lo + step * 6.0
        t6 = lo + step * 7.0
        t7 = lo + step * 8.0
        t8 = lo + step * 9.0
        t9 = lo + step * 10.0
        t10 = lo + step * 11.0
        t11 = lo + step * 12.0
        t12 = lo + step * 13.0
        t13 = lo + step * 14.0
        t14 = lo + step * 15.0
        t15 = lo + step * 16.0
        a0 = tl.zeros((BLOCK,), dtype=tl.float32)
        a1 = tl.zeros((BLOCK,), dtype=tl.float32)
        a2 = tl.zeros((BLOCK,), dtype=tl.float32)
        a3 = tl.zeros((BLOCK,), dtype=tl.float32)
        a4 = tl.zeros((BLOCK,), dtype=tl.float32)
        a5 = tl.zeros((BLOCK,), dtype=tl.float32)
        a6 = tl.zeros((BLOCK,), dtype=tl.float32)
        a7 = tl.zeros((BLOCK,), dtype=tl.float32)
        a8 = tl.zeros((BLOCK,), dtype=tl.float32)
        a9 = tl.zeros((BLOCK,), dtype=tl.float32)
        a10 = tl.zeros((BLOCK,), dtype=tl.float32)
        a11 = tl.zeros((BLOCK,), dtype=tl.float32)
        a12 = tl.zeros((BLOCK,), dtype=tl.float32)
        a13 = tl.zeros((BLOCK,), dtype=tl.float32)
        a14 = tl.zeros((BLOCK,), dtype=tl.float32)
        a15 = tl.zeros((BLOCK,), dtype=tl.float32)
        tot = tl.zeros((BLOCK,), dtype=tl.float32)
        atm = tl.zeros((BLOCK,), dtype=tl.float32)
        for off in range(start, start + CHUNK, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            x = tl.load(base + idx, mask=idx < V, other=float("-inf"))
            w = tl.exp(x - m)
            a0 += tl.where(x >= t0, w, 0.0)
            a1 += tl.where(x >= t1, w, 0.0)
            a2 += tl.where(x >= t2, w, 0.0)
            a3 += tl.where(x >= t3, w, 0.0)
            a4 += tl.where(x >= t4, w, 0.0)
            a5 += tl.where(x >= t5, w, 0.0)
            a6 += tl.where(x >= t6, w, 0.0)
            a7 += tl.where(x >= t7, w, 0.0)
            a8 += tl.where(x >= t8, w, 0.0)
            a9 += tl.where(x >= t9, w, 0.0)
            a10 += tl.where(x >= t10, w, 0.0)
            a11 += tl.where(x >= t11, w, 0.0)
            a12 += tl.where(x >= t12, w, 0.0)
            a13 += tl.where(x >= t13, w, 0.0)
            a14 += tl.where(x >= t14, w, 0.0)
            a15 += tl.where(x >= t15, w, 0.0)
            if FIRST:
                tot += w
                atm += tl.where(x >= m, 1.0, 0.0)
        Facc = tl.zeros((NC,), dtype=tl.float32)
        Facc = tl.where(jj == 0, tl.sum(a0, axis=0), Facc)
        Facc = tl.where(jj == 1, tl.sum(a1, axis=0), Facc)
        Facc = tl.where(jj == 2, tl.sum(a2, axis=0), Facc)
        Facc = tl.where(jj == 3, tl.sum(a3, axis=0), Facc)
        Facc = tl.where(jj == 4, tl.sum(a4, axis=0), Facc)
        Facc = tl.where(jj == 5, tl.sum(a5, axis=0), Facc)
        Facc = tl.where(jj == 6, tl.sum(a6, axis=0), Facc)
        Facc = tl.where(jj == 7, tl.sum(a7, axis=0), Facc)
        Facc = tl.where(jj == 8, tl.sum(a8, axis=0), Facc)
        Facc = tl.where(jj == 9, tl.sum(a9, axis=0), Facc)
        Facc = tl.where(jj == 10, tl.sum(a10, axis=0), Facc)
        Facc = tl.where(jj == 11, tl.sum(a11, axis=0), Facc)
        Facc = tl.where(jj == 12, tl.sum(a12, axis=0), Facc)
        Facc = tl.where(jj == 13, tl.sum(a13, axis=0), Facc)
        Facc = tl.where(jj == 14, tl.sum(a14, axis=0), Facc)
        Facc = tl.where(jj == 15, tl.sum(a15, axis=0), Facc)
        tl.atomic_add(F_ptr + (r * B + row) * NC + jj, Facc)
        if FIRST:
            tl.atomic_add(tot_ptr + row, tl.sum(tot, axis=0))
            tl.atomic_add(tot_ptr + B + row, tl.sum(atm, axis=0))


def _tp1d_launch(logits, p, seed, block, chunks):
    assert TP_NC == 16, "the 1-D round kernel is generated for NC = 16"
    B, V = logits.shape
    chunk = triton.cdiv(triton.cdiv(V, chunks), block) * block
    C = triton.cdiv(V, chunk)
    dev = logits.device
    mm = torch.empty((B, 2), device=dev, dtype=torch.float32)
    mm[:, 0] = float("-inf")
    mm[:, 1] = float("inf")
    tot = torch.zeros((2, B), device=dev, dtype=torch.float32)
    F = torch.zeros((TP_ROUNDS, B, TP_NC), device=dev, dtype=torch.float32)
    lohi = torch.empty((TP_ROUNDS, B, 2), device=dev, dtype=torch.float32)
    grid = (B, C)
    _tp1d_stats_kernel[grid](logits, logits.stride(0), V, chunk, mm, BLOCK=block, num_warps=_TP1D_WARPS)
    for r in range(TP_ROUNDS):
        _tp1d_round_kernel[grid](logits, logits.stride(0), V, chunk, r, mm, tot, p, F, lohi, B, 0, mm, mm, C,
                                 BLOCK=block, NC=TP_NC, FIRST=(r == 0), FINAL=False, num_warps=_TP1D_WARPS)
    outv = torch.empty((B, C), device=dev, dtype=torch.float32)
    outi = torch.empty((B, C), device=dev, dtype=torch.int32)
    _tp1d_round_kernel[grid](logits, logits.stride(0), V, chunk, TP_ROUNDS, mm, tot, p, F, lohi, B, seed,
                             outv, outi, C, BLOCK=block, NC=TP_NC, FIRST=False, FINAL=True, num_warps=_TP1D_WARPS)
    out = torch.empty((B,), device=dev, dtype=torch.int64)
    _tp_sample_reduce_kernel[(B,)](outv, outi, out, C, CP=triton.next_power_of_2(C), num_warps=1)
    return out


def _tp1d_warm(logits, p):
    # compile every table configuration once per (V, device) on the first eager call
    key = (logits.shape[1], logits.device)
    if key in _TP1D_WARMED or torch.cuda.is_current_stream_capturing():
        return
    _TP1D_WARMED.add(key)
    dummy = logits[:1].clone()
    for block, chunks in sorted({(b, c) for _, b, c in _TP1D_TABLE}):
        _tp1d_launch(dummy, p[:1], 0, block, chunks)


def sample_top_p_triton_1d(logits: torch.Tensor, p: torch.Tensor, seed: int) -> torch.Tensor:
    """Same contract and draws as the 2-D sample_top_p_triton (identical thresholds and Philox stream)."""
    assert logits.dim() == 2 and logits.dtype == torch.float32 and logits.stride(1) == 1
    _tp1d_warm(logits, p)
    block, chunks = _tp1d_config(logits.shape[0])
    return _tp1d_launch(logits, p, seed, block, chunks)


_sample_top_p_triton_2d = sample_top_p_triton
if _TP1D_ON:
    sample_top_p_triton = sample_top_p_triton_1d  # noqa: F811


# ---------------------------------------------------------------------------
# ASTRA-S17: on by default (VLLM_FL_METAX_TP1D_NC=0 disables, on top of VLLM_FL_METAX_TP1D=1) fewer thresholds per
# round. The 1-D round kernel is compare-bound on BI-V150 (~21 us + 6.2 us x NC per pass at 64 rows), so NC = 4
# (13 rounds) or NC = 8 (10 rounds) beats NC = 16 (7 rounds); resolution (NC+1)^ROUNDS >= 17^7 is kept, the
# threshold formula / Philox stream / tie rule are unchanged and 32 seeds x 15 row counts drew identical ids
# (sampling_nc_20261101). Per-row-count table; every configuration is compiled on the first call.
# ---------------------------------------------------------------------------
_TP1D_NC_ON = _TP1D_ON and _os.environ.get("VLLM_FL_METAX_TP1D_NC", "1") == "1"
# (max rows, NC, ROUNDS, BLOCK, chunks per row), num_warps 4
_TP1D_NC_TABLE = ((1, 8, 10, 1024, 32), (2, 8, 10, 1024, 32), (4, 8, 10, 256, 32), (8, 8, 10, 256, 32),
                  (16, 8, 10, 1024, 16), (24, 4, 13, 2048, 8), (32, 4, 13, 1024, 16), (48, 4, 13, 2048, 8),
                  (64, 4, 13, 1024, 8), (96, 4, 13, 1024, 16), (128, 4, 13, 1024, 8), (256, 4, 13, 1024, 4))
_TP1D_NC_WARMED = set()


def _tp1d_nc_config(B):
    for row in _TP1D_NC_TABLE:
        if B <= row[0]:
            return row[1:]
    return _TP1D_NC_TABLE[-1][1:]


@triton.jit(do_not_specialize=["CHUNK", "r", "B", "seed", "NCHUNK"])
def _tp1d_round_nc4_kernel(x_ptr, stride_row, V, CHUNK, r, mm_ptr, tot_ptr, p_ptr, F_ptr, lohi_ptr,
                              B, seed, outv_ptr, outi_ptr, NCHUNK,
                              BLOCK: tl.constexpr, NC: tl.constexpr, FIRST: tl.constexpr, FINAL: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1)
    jj = tl.arange(0, NC)
    m = tl.load(mm_ptr + row * 2)
    mn = tl.load(mm_ptr + row * 2 + 1)
    p = tl.load(p_ptr + row).to(tl.float32)
    base = x_ptr + row.to(tl.int64) * stride_row
    start = c * CHUNK
    if FIRST:
        lo = mn
        hi = m
    else:
        total = tl.load(tot_ptr + row)
        target = p * total
        plo = tl.load(lohi_ptr + ((r - 1) * B + row) * 2)
        phi = tl.load(lohi_ptr + ((r - 1) * B + row) * 2 + 1)
        pstep = (phi - plo) / (NC + 1)
        pt = plo + pstep * (jj + 1).to(tl.float32)
        Fp = tl.load(F_ptr + ((r - 1) * B + row) * NC + jj)
        best = tl.max(tl.where(Fp >= target, jj, -1), axis=0)
        t_best = tl.max(tl.where(jj == best, pt, float("-inf")), axis=0)
        t_next = tl.max(tl.where(jj == best + 1, pt, float("-inf")), axis=0)
        lo = tl.where(best >= 0, t_best, plo)
        hi = tl.where(best == NC - 1, phi, t_next)
    if FINAL:
        total = tl.load(tot_ptr + row)
        at_max = tl.load(tot_ptr + B + row)
        tau = lo
        tau = tl.where(at_max >= p * total, m, tau)
        tau = tl.where(p >= 1.0, float("-inf"), tau)
        best_v = tl.full((BLOCK,), float("-inf"), tl.float32)
        best_i = tl.zeros((BLOCK,), tl.int32)
        for off in range(start, start + CHUNK, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            msk = idx < V
            x = tl.load(base + idx, mask=msk, other=float("-inf"))
            u = tl.maximum(tl.rand(seed, row * V + idx), 1.0e-30)
            e = -tl.log(u)
            score = tl.where(msk & (x >= tau), x - tl.log(e), float("-inf"))
            upd = score > best_v
            best_v = tl.where(upd, score, best_v)
            best_i = tl.where(upd, idx, best_i)
        v = tl.max(best_v, axis=0)
        i = tl.min(tl.where(best_v == v, best_i, V), axis=0)
        tl.store(outv_ptr + row * NCHUNK + c, v)
        tl.store(outi_ptr + row * NCHUNK + c, i)
    else:
        if c == 0:
            tl.store(lohi_ptr + (r * B + row) * 2, lo)
            tl.store(lohi_ptr + (r * B + row) * 2 + 1, hi)
        step = (hi - lo) / (NC + 1)
        t0 = lo + step * 1.0
        t1 = lo + step * 2.0
        t2 = lo + step * 3.0
        t3 = lo + step * 4.0
        a0 = tl.zeros((BLOCK,), dtype=tl.float32)
        a1 = tl.zeros((BLOCK,), dtype=tl.float32)
        a2 = tl.zeros((BLOCK,), dtype=tl.float32)
        a3 = tl.zeros((BLOCK,), dtype=tl.float32)
        tot = tl.zeros((BLOCK,), dtype=tl.float32)
        atm = tl.zeros((BLOCK,), dtype=tl.float32)
        for off in range(start, start + CHUNK, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            x = tl.load(base + idx, mask=idx < V, other=float("-inf"))
            w = tl.exp(x - m)
            a0 += tl.where(x >= t0, w, 0.0)
            a1 += tl.where(x >= t1, w, 0.0)
            a2 += tl.where(x >= t2, w, 0.0)
            a3 += tl.where(x >= t3, w, 0.0)
            if FIRST:
                tot += w
                atm += tl.where(x >= m, 1.0, 0.0)
        Facc = tl.zeros((NC,), dtype=tl.float32)
        Facc = tl.where(jj == 0, tl.sum(a0, axis=0), Facc)
        Facc = tl.where(jj == 1, tl.sum(a1, axis=0), Facc)
        Facc = tl.where(jj == 2, tl.sum(a2, axis=0), Facc)
        Facc = tl.where(jj == 3, tl.sum(a3, axis=0), Facc)
        tl.atomic_add(F_ptr + (r * B + row) * NC + jj, Facc)
        if FIRST:
            tl.atomic_add(tot_ptr + row, tl.sum(tot, axis=0))
            tl.atomic_add(tot_ptr + B + row, tl.sum(atm, axis=0))


@triton.jit(do_not_specialize=["CHUNK", "r", "B", "seed", "NCHUNK"])
def _tp1d_round_nc8_kernel(x_ptr, stride_row, V, CHUNK, r, mm_ptr, tot_ptr, p_ptr, F_ptr, lohi_ptr,
                              B, seed, outv_ptr, outi_ptr, NCHUNK,
                              BLOCK: tl.constexpr, NC: tl.constexpr, FIRST: tl.constexpr, FINAL: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1)
    jj = tl.arange(0, NC)
    m = tl.load(mm_ptr + row * 2)
    mn = tl.load(mm_ptr + row * 2 + 1)
    p = tl.load(p_ptr + row).to(tl.float32)
    base = x_ptr + row.to(tl.int64) * stride_row
    start = c * CHUNK
    if FIRST:
        lo = mn
        hi = m
    else:
        total = tl.load(tot_ptr + row)
        target = p * total
        plo = tl.load(lohi_ptr + ((r - 1) * B + row) * 2)
        phi = tl.load(lohi_ptr + ((r - 1) * B + row) * 2 + 1)
        pstep = (phi - plo) / (NC + 1)
        pt = plo + pstep * (jj + 1).to(tl.float32)
        Fp = tl.load(F_ptr + ((r - 1) * B + row) * NC + jj)
        best = tl.max(tl.where(Fp >= target, jj, -1), axis=0)
        t_best = tl.max(tl.where(jj == best, pt, float("-inf")), axis=0)
        t_next = tl.max(tl.where(jj == best + 1, pt, float("-inf")), axis=0)
        lo = tl.where(best >= 0, t_best, plo)
        hi = tl.where(best == NC - 1, phi, t_next)
    if FINAL:
        total = tl.load(tot_ptr + row)
        at_max = tl.load(tot_ptr + B + row)
        tau = lo
        tau = tl.where(at_max >= p * total, m, tau)
        tau = tl.where(p >= 1.0, float("-inf"), tau)
        best_v = tl.full((BLOCK,), float("-inf"), tl.float32)
        best_i = tl.zeros((BLOCK,), tl.int32)
        for off in range(start, start + CHUNK, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            msk = idx < V
            x = tl.load(base + idx, mask=msk, other=float("-inf"))
            u = tl.maximum(tl.rand(seed, row * V + idx), 1.0e-30)
            e = -tl.log(u)
            score = tl.where(msk & (x >= tau), x - tl.log(e), float("-inf"))
            upd = score > best_v
            best_v = tl.where(upd, score, best_v)
            best_i = tl.where(upd, idx, best_i)
        v = tl.max(best_v, axis=0)
        i = tl.min(tl.where(best_v == v, best_i, V), axis=0)
        tl.store(outv_ptr + row * NCHUNK + c, v)
        tl.store(outi_ptr + row * NCHUNK + c, i)
    else:
        if c == 0:
            tl.store(lohi_ptr + (r * B + row) * 2, lo)
            tl.store(lohi_ptr + (r * B + row) * 2 + 1, hi)
        step = (hi - lo) / (NC + 1)
        t0 = lo + step * 1.0
        t1 = lo + step * 2.0
        t2 = lo + step * 3.0
        t3 = lo + step * 4.0
        t4 = lo + step * 5.0
        t5 = lo + step * 6.0
        t6 = lo + step * 7.0
        t7 = lo + step * 8.0
        a0 = tl.zeros((BLOCK,), dtype=tl.float32)
        a1 = tl.zeros((BLOCK,), dtype=tl.float32)
        a2 = tl.zeros((BLOCK,), dtype=tl.float32)
        a3 = tl.zeros((BLOCK,), dtype=tl.float32)
        a4 = tl.zeros((BLOCK,), dtype=tl.float32)
        a5 = tl.zeros((BLOCK,), dtype=tl.float32)
        a6 = tl.zeros((BLOCK,), dtype=tl.float32)
        a7 = tl.zeros((BLOCK,), dtype=tl.float32)
        tot = tl.zeros((BLOCK,), dtype=tl.float32)
        atm = tl.zeros((BLOCK,), dtype=tl.float32)
        for off in range(start, start + CHUNK, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            x = tl.load(base + idx, mask=idx < V, other=float("-inf"))
            w = tl.exp(x - m)
            a0 += tl.where(x >= t0, w, 0.0)
            a1 += tl.where(x >= t1, w, 0.0)
            a2 += tl.where(x >= t2, w, 0.0)
            a3 += tl.where(x >= t3, w, 0.0)
            a4 += tl.where(x >= t4, w, 0.0)
            a5 += tl.where(x >= t5, w, 0.0)
            a6 += tl.where(x >= t6, w, 0.0)
            a7 += tl.where(x >= t7, w, 0.0)
            if FIRST:
                tot += w
                atm += tl.where(x >= m, 1.0, 0.0)
        Facc = tl.zeros((NC,), dtype=tl.float32)
        Facc = tl.where(jj == 0, tl.sum(a0, axis=0), Facc)
        Facc = tl.where(jj == 1, tl.sum(a1, axis=0), Facc)
        Facc = tl.where(jj == 2, tl.sum(a2, axis=0), Facc)
        Facc = tl.where(jj == 3, tl.sum(a3, axis=0), Facc)
        Facc = tl.where(jj == 4, tl.sum(a4, axis=0), Facc)
        Facc = tl.where(jj == 5, tl.sum(a5, axis=0), Facc)
        Facc = tl.where(jj == 6, tl.sum(a6, axis=0), Facc)
        Facc = tl.where(jj == 7, tl.sum(a7, axis=0), Facc)
        tl.atomic_add(F_ptr + (r * B + row) * NC + jj, Facc)
        if FIRST:
            tl.atomic_add(tot_ptr + row, tl.sum(tot, axis=0))
            tl.atomic_add(tot_ptr + B + row, tl.sum(atm, axis=0))

_TP1D_NC_ROUND = {4: _tp1d_round_nc4_kernel, 8: _tp1d_round_nc8_kernel}


def _tp1d_nc_launch(logits, p, seed, nc, rounds, block, chunks):
    B, V = logits.shape
    chunk = triton.cdiv(triton.cdiv(V, chunks), block) * block
    C = triton.cdiv(V, chunk)
    dev = logits.device
    mm = torch.empty((B, 2), device=dev, dtype=torch.float32)
    mm[:, 0] = float("-inf")
    mm[:, 1] = float("inf")
    tot = torch.zeros((2, B), device=dev, dtype=torch.float32)
    F = torch.zeros((rounds, B, nc), device=dev, dtype=torch.float32)
    lohi = torch.empty((rounds, B, 2), device=dev, dtype=torch.float32)
    grid = (B, C)
    kernel = _TP1D_NC_ROUND[nc]
    _tp1d_stats_kernel[grid](logits, logits.stride(0), V, chunk, mm, BLOCK=block, num_warps=_TP1D_WARPS)
    for r in range(rounds):
        kernel[grid](logits, logits.stride(0), V, chunk, r, mm, tot, p, F, lohi, B, 0, mm, mm, C,
                     BLOCK=block, NC=nc, FIRST=(r == 0), FINAL=False, num_warps=_TP1D_WARPS)
    outv = torch.empty((B, C), device=dev, dtype=torch.float32)
    outi = torch.empty((B, C), device=dev, dtype=torch.int32)
    kernel[grid](logits, logits.stride(0), V, chunk, rounds, mm, tot, p, F, lohi, B, seed, outv, outi, C,
                 BLOCK=block, NC=nc, FIRST=False, FINAL=True, num_warps=_TP1D_WARPS)
    out = torch.empty((B,), device=dev, dtype=torch.int64)
    _tp_sample_reduce_kernel[(B,)](outv, outi, out, C, CP=triton.next_power_of_2(C), num_warps=1)
    return out


def _tp1d_nc_warm(logits, p):
    key = (logits.shape[1], logits.device)
    if key in _TP1D_NC_WARMED or torch.cuda.is_current_stream_capturing():
        return
    _TP1D_NC_WARMED.add(key)
    dummy = logits[:1].clone()
    for cfg in sorted({row[1:] for row in _TP1D_NC_TABLE}):
        _tp1d_nc_launch(dummy, p[:1], 0, *cfg)


def sample_top_p_triton_1d_nc(logits: torch.Tensor, p: torch.Tensor, seed: int) -> torch.Tensor:
    """Same contract and draws as sample_top_p_triton_1d, with the per-row-count NC / ROUNDS table."""
    assert logits.dim() == 2 and logits.dtype == torch.float32 and logits.stride(1) == 1
    _tp1d_nc_warm(logits, p)
    return _tp1d_nc_launch(logits, p, seed, *_tp1d_nc_config(logits.shape[0]))


if _TP1D_NC_ON:
    sample_top_p_triton = sample_top_p_triton_1d_nc  # noqa: F811


# ---------------------------------------------------------------------------
# ASTRA-S18: on by default (VLLM_FL_METAX_TP1D_BF16=0 disables, on top of VLLM_FL_METAX_TP1D_NC=1) NC4 / NC8 sampler
# that also accepts bf16 logits: copies of the S17 stats / round kernels whose logits loads are upcast in-register
# (.to(tl.float32), exact for bf16 and a no-op for fp32), so the sampler bypass in patch_sampler.py can skip vLLM's
# [B, vocab] logits.to(float32) copy (~0.1 ms per 64-row step on BI-V150). Every value the kernels compute on is the
# same fp32 number as in S17, so thresholds, Philox stream and tie rule -- and the drawn ids -- are identical
# (sampling_bf16_20261102: 18 row counts x 16 seeds and real decode logits). Same per-row-count table; every
# configuration is compiled per dtype on first use.
# ---------------------------------------------------------------------------
_TP1D_BF16_ON = _TP1D_NC_ON and _os.environ.get("VLLM_FL_METAX_TP1D_BF16", "1") == "1"
_TP1D_BF16_WARMED = set()


@triton.jit(do_not_specialize=["CHUNK"])
def _tp1d_bf16_stats_kernel(x_ptr, stride_row, V, CHUNK, mm_ptr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1)
    base = x_ptr + row.to(tl.int64) * stride_row
    vmax = tl.full((BLOCK,), float("-inf"), tl.float32)
    vmin = tl.full((BLOCK,), float("inf"), tl.float32)
    start = c * CHUNK
    for off in range(start, start + CHUNK, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        x = tl.load(base + idx, mask=idx < V, other=float("-inf")).to(tl.float32)
        vmax = tl.maximum(vmax, x)
        vmin = tl.minimum(vmin, tl.where(x > float("-inf"), x, float("inf")))
    tl.atomic_max(mm_ptr + row * 2, tl.max(vmax, axis=0))
    tl.atomic_min(mm_ptr + row * 2 + 1, tl.min(vmin, axis=0))


@triton.jit(do_not_specialize=["CHUNK", "r", "B", "seed", "NCHUNK"])
def _tp1d_bf16_nc4_kernel(x_ptr, stride_row, V, CHUNK, r, mm_ptr, tot_ptr, p_ptr, F_ptr, lohi_ptr,
                              B, seed, outv_ptr, outi_ptr, NCHUNK,
                              BLOCK: tl.constexpr, NC: tl.constexpr, FIRST: tl.constexpr, FINAL: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1)
    jj = tl.arange(0, NC)
    m = tl.load(mm_ptr + row * 2)
    mn = tl.load(mm_ptr + row * 2 + 1)
    p = tl.load(p_ptr + row).to(tl.float32)
    base = x_ptr + row.to(tl.int64) * stride_row
    start = c * CHUNK
    if FIRST:
        lo = mn
        hi = m
    else:
        total = tl.load(tot_ptr + row)
        target = p * total
        plo = tl.load(lohi_ptr + ((r - 1) * B + row) * 2)
        phi = tl.load(lohi_ptr + ((r - 1) * B + row) * 2 + 1)
        pstep = (phi - plo) / (NC + 1)
        pt = plo + pstep * (jj + 1).to(tl.float32)
        Fp = tl.load(F_ptr + ((r - 1) * B + row) * NC + jj)
        best = tl.max(tl.where(Fp >= target, jj, -1), axis=0)
        t_best = tl.max(tl.where(jj == best, pt, float("-inf")), axis=0)
        t_next = tl.max(tl.where(jj == best + 1, pt, float("-inf")), axis=0)
        lo = tl.where(best >= 0, t_best, plo)
        hi = tl.where(best == NC - 1, phi, t_next)
    if FINAL:
        total = tl.load(tot_ptr + row)
        at_max = tl.load(tot_ptr + B + row)
        tau = lo
        tau = tl.where(at_max >= p * total, m, tau)
        tau = tl.where(p >= 1.0, float("-inf"), tau)
        best_v = tl.full((BLOCK,), float("-inf"), tl.float32)
        best_i = tl.zeros((BLOCK,), tl.int32)
        for off in range(start, start + CHUNK, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            msk = idx < V
            x = tl.load(base + idx, mask=msk, other=float("-inf")).to(tl.float32)
            u = tl.maximum(tl.rand(seed, row * V + idx), 1.0e-30)
            e = -tl.log(u)
            score = tl.where(msk & (x >= tau), x - tl.log(e), float("-inf"))
            upd = score > best_v
            best_v = tl.where(upd, score, best_v)
            best_i = tl.where(upd, idx, best_i)
        v = tl.max(best_v, axis=0)
        i = tl.min(tl.where(best_v == v, best_i, V), axis=0)
        tl.store(outv_ptr + row * NCHUNK + c, v)
        tl.store(outi_ptr + row * NCHUNK + c, i)
    else:
        if c == 0:
            tl.store(lohi_ptr + (r * B + row) * 2, lo)
            tl.store(lohi_ptr + (r * B + row) * 2 + 1, hi)
        step = (hi - lo) / (NC + 1)
        t0 = lo + step * 1.0
        t1 = lo + step * 2.0
        t2 = lo + step * 3.0
        t3 = lo + step * 4.0
        a0 = tl.zeros((BLOCK,), dtype=tl.float32)
        a1 = tl.zeros((BLOCK,), dtype=tl.float32)
        a2 = tl.zeros((BLOCK,), dtype=tl.float32)
        a3 = tl.zeros((BLOCK,), dtype=tl.float32)
        tot = tl.zeros((BLOCK,), dtype=tl.float32)
        atm = tl.zeros((BLOCK,), dtype=tl.float32)
        for off in range(start, start + CHUNK, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            x = tl.load(base + idx, mask=idx < V, other=float("-inf")).to(tl.float32)
            w = tl.exp(x - m)
            a0 += tl.where(x >= t0, w, 0.0)
            a1 += tl.where(x >= t1, w, 0.0)
            a2 += tl.where(x >= t2, w, 0.0)
            a3 += tl.where(x >= t3, w, 0.0)
            if FIRST:
                tot += w
                atm += tl.where(x >= m, 1.0, 0.0)
        Facc = tl.zeros((NC,), dtype=tl.float32)
        Facc = tl.where(jj == 0, tl.sum(a0, axis=0), Facc)
        Facc = tl.where(jj == 1, tl.sum(a1, axis=0), Facc)
        Facc = tl.where(jj == 2, tl.sum(a2, axis=0), Facc)
        Facc = tl.where(jj == 3, tl.sum(a3, axis=0), Facc)
        tl.atomic_add(F_ptr + (r * B + row) * NC + jj, Facc)
        if FIRST:
            tl.atomic_add(tot_ptr + row, tl.sum(tot, axis=0))
            tl.atomic_add(tot_ptr + B + row, tl.sum(atm, axis=0))


@triton.jit(do_not_specialize=["CHUNK", "r", "B", "seed", "NCHUNK"])
def _tp1d_bf16_nc8_kernel(x_ptr, stride_row, V, CHUNK, r, mm_ptr, tot_ptr, p_ptr, F_ptr, lohi_ptr,
                              B, seed, outv_ptr, outi_ptr, NCHUNK,
                              BLOCK: tl.constexpr, NC: tl.constexpr, FIRST: tl.constexpr, FINAL: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1)
    jj = tl.arange(0, NC)
    m = tl.load(mm_ptr + row * 2)
    mn = tl.load(mm_ptr + row * 2 + 1)
    p = tl.load(p_ptr + row).to(tl.float32)
    base = x_ptr + row.to(tl.int64) * stride_row
    start = c * CHUNK
    if FIRST:
        lo = mn
        hi = m
    else:
        total = tl.load(tot_ptr + row)
        target = p * total
        plo = tl.load(lohi_ptr + ((r - 1) * B + row) * 2)
        phi = tl.load(lohi_ptr + ((r - 1) * B + row) * 2 + 1)
        pstep = (phi - plo) / (NC + 1)
        pt = plo + pstep * (jj + 1).to(tl.float32)
        Fp = tl.load(F_ptr + ((r - 1) * B + row) * NC + jj)
        best = tl.max(tl.where(Fp >= target, jj, -1), axis=0)
        t_best = tl.max(tl.where(jj == best, pt, float("-inf")), axis=0)
        t_next = tl.max(tl.where(jj == best + 1, pt, float("-inf")), axis=0)
        lo = tl.where(best >= 0, t_best, plo)
        hi = tl.where(best == NC - 1, phi, t_next)
    if FINAL:
        total = tl.load(tot_ptr + row)
        at_max = tl.load(tot_ptr + B + row)
        tau = lo
        tau = tl.where(at_max >= p * total, m, tau)
        tau = tl.where(p >= 1.0, float("-inf"), tau)
        best_v = tl.full((BLOCK,), float("-inf"), tl.float32)
        best_i = tl.zeros((BLOCK,), tl.int32)
        for off in range(start, start + CHUNK, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            msk = idx < V
            x = tl.load(base + idx, mask=msk, other=float("-inf")).to(tl.float32)
            u = tl.maximum(tl.rand(seed, row * V + idx), 1.0e-30)
            e = -tl.log(u)
            score = tl.where(msk & (x >= tau), x - tl.log(e), float("-inf"))
            upd = score > best_v
            best_v = tl.where(upd, score, best_v)
            best_i = tl.where(upd, idx, best_i)
        v = tl.max(best_v, axis=0)
        i = tl.min(tl.where(best_v == v, best_i, V), axis=0)
        tl.store(outv_ptr + row * NCHUNK + c, v)
        tl.store(outi_ptr + row * NCHUNK + c, i)
    else:
        if c == 0:
            tl.store(lohi_ptr + (r * B + row) * 2, lo)
            tl.store(lohi_ptr + (r * B + row) * 2 + 1, hi)
        step = (hi - lo) / (NC + 1)
        t0 = lo + step * 1.0
        t1 = lo + step * 2.0
        t2 = lo + step * 3.0
        t3 = lo + step * 4.0
        t4 = lo + step * 5.0
        t5 = lo + step * 6.0
        t6 = lo + step * 7.0
        t7 = lo + step * 8.0
        a0 = tl.zeros((BLOCK,), dtype=tl.float32)
        a1 = tl.zeros((BLOCK,), dtype=tl.float32)
        a2 = tl.zeros((BLOCK,), dtype=tl.float32)
        a3 = tl.zeros((BLOCK,), dtype=tl.float32)
        a4 = tl.zeros((BLOCK,), dtype=tl.float32)
        a5 = tl.zeros((BLOCK,), dtype=tl.float32)
        a6 = tl.zeros((BLOCK,), dtype=tl.float32)
        a7 = tl.zeros((BLOCK,), dtype=tl.float32)
        tot = tl.zeros((BLOCK,), dtype=tl.float32)
        atm = tl.zeros((BLOCK,), dtype=tl.float32)
        for off in range(start, start + CHUNK, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            x = tl.load(base + idx, mask=idx < V, other=float("-inf")).to(tl.float32)
            w = tl.exp(x - m)
            a0 += tl.where(x >= t0, w, 0.0)
            a1 += tl.where(x >= t1, w, 0.0)
            a2 += tl.where(x >= t2, w, 0.0)
            a3 += tl.where(x >= t3, w, 0.0)
            a4 += tl.where(x >= t4, w, 0.0)
            a5 += tl.where(x >= t5, w, 0.0)
            a6 += tl.where(x >= t6, w, 0.0)
            a7 += tl.where(x >= t7, w, 0.0)
            if FIRST:
                tot += w
                atm += tl.where(x >= m, 1.0, 0.0)
        Facc = tl.zeros((NC,), dtype=tl.float32)
        Facc = tl.where(jj == 0, tl.sum(a0, axis=0), Facc)
        Facc = tl.where(jj == 1, tl.sum(a1, axis=0), Facc)
        Facc = tl.where(jj == 2, tl.sum(a2, axis=0), Facc)
        Facc = tl.where(jj == 3, tl.sum(a3, axis=0), Facc)
        Facc = tl.where(jj == 4, tl.sum(a4, axis=0), Facc)
        Facc = tl.where(jj == 5, tl.sum(a5, axis=0), Facc)
        Facc = tl.where(jj == 6, tl.sum(a6, axis=0), Facc)
        Facc = tl.where(jj == 7, tl.sum(a7, axis=0), Facc)
        tl.atomic_add(F_ptr + (r * B + row) * NC + jj, Facc)
        if FIRST:
            tl.atomic_add(tot_ptr + row, tl.sum(tot, axis=0))
            tl.atomic_add(tot_ptr + B + row, tl.sum(atm, axis=0))


_TP1D_BF16_ROUND = {4: _tp1d_bf16_nc4_kernel, 8: _tp1d_bf16_nc8_kernel}


def _tp1d_bf16_launch(logits, p, seed, nc, rounds, block, chunks):
    B, V = logits.shape
    chunk = triton.cdiv(triton.cdiv(V, chunks), block) * block
    C = triton.cdiv(V, chunk)
    dev = logits.device
    mm = torch.empty((B, 2), device=dev, dtype=torch.float32)
    mm[:, 0] = float("-inf")
    mm[:, 1] = float("inf")
    tot = torch.zeros((2, B), device=dev, dtype=torch.float32)
    F = torch.zeros((rounds, B, nc), device=dev, dtype=torch.float32)
    lohi = torch.empty((rounds, B, 2), device=dev, dtype=torch.float32)
    grid = (B, C)
    kernel = _TP1D_BF16_ROUND[nc]
    _tp1d_bf16_stats_kernel[grid](logits, logits.stride(0), V, chunk, mm, BLOCK=block, num_warps=_TP1D_WARPS)
    for r in range(rounds):
        kernel[grid](logits, logits.stride(0), V, chunk, r, mm, tot, p, F, lohi, B, 0, mm, mm, C,
                     BLOCK=block, NC=nc, FIRST=(r == 0), FINAL=False, num_warps=_TP1D_WARPS)
    outv = torch.empty((B, C), device=dev, dtype=torch.float32)
    outi = torch.empty((B, C), device=dev, dtype=torch.int32)
    kernel[grid](logits, logits.stride(0), V, chunk, rounds, mm, tot, p, F, lohi, B, seed, outv, outi, C,
                 BLOCK=block, NC=nc, FIRST=False, FINAL=True, num_warps=_TP1D_WARPS)
    out = torch.empty((B,), device=dev, dtype=torch.int64)
    _tp_sample_reduce_kernel[(B,)](outv, outi, out, C, CP=triton.next_power_of_2(C), num_warps=1)
    return out


def _tp1d_bf16_warm(logits, p):
    key = (logits.shape[1], logits.device, logits.dtype)
    if key in _TP1D_BF16_WARMED or torch.cuda.is_current_stream_capturing():
        return
    _TP1D_BF16_WARMED.add(key)
    dummy = logits[:1].clone()
    for cfg in sorted({row[1:] for row in _TP1D_NC_TABLE}):
        _tp1d_bf16_launch(dummy, p[:1], 0, *cfg)


def sample_top_p_triton_1d_bf16(logits: torch.Tensor, p: torch.Tensor, seed: int) -> torch.Tensor:
    """Same contract and draws as sample_top_p_triton_1d_nc; also accepts bf16 logits (exact in-register upcast)."""
    assert logits.dim() == 2 and logits.dtype in (torch.float32, torch.bfloat16) and logits.stride(1) == 1
    _tp1d_bf16_warm(logits, p)
    return _tp1d_bf16_launch(logits, p, seed, *_tp1d_nc_config(logits.shape[0]))


if _TP1D_BF16_ON:
    sample_top_p_triton = sample_top_p_triton_1d_bf16  # noqa: F811
