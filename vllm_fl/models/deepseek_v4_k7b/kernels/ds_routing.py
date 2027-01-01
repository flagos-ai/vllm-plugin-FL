# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Adapt FlagGems-vLLM gating to the C550 text router's out-parameter ABI (v2 direct CompiledKernel.run)."""

import torch
import triton
import triton.language as tl
from ds_triton_fast import FastTritonKernel


@triton.jit
def dsv4_finalize_router(
    W,
    I,
    S,
    TW,
    TI,
    TOKENS,
    PAD,
    ROWS,
    K: tl.constexpr,
    HASH: tl.constexpr,
    HAS_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, slot = off // K, off % K
    active = row < ROWS
    masked = tl.full((BLOCK,), False, tl.int1)
    if HAS_PAD:
        masked = tl.load(PAD + row, mask=active, other=0) != 0
    if HASH:
        valid = active & (masked | (tl.load(TOKENS + row, mask=active, other=-1) >= 0))
        weight = tl.load(TW + off, mask=valid, other=0.0)
        expert = tl.load(TI + off, mask=valid, other=-1)
        tl.store(W + off, tl.where(masked, 0.0, weight), mask=valid)
        tl.store(I + off, tl.where(masked, -1, expert), mask=valid)
    else:
        tl.store(W + off, 0.0, mask=active & masked)
        tl.store(I + off, -1, mask=active & masked)
        tl.store(S + off, slot * ROWS + row, mask=active)


_FINALIZE_L = FastTritonKernel(dsv4_finalize_router, num_warps=1)


def route(
    fgv,
    weights,
    ids,
    slots,
    gating,
    renormalize,
    factor,
    bias=None,
    input_ids=None,
    tid2eid=None,
    is_padding=None,
):
    rows, k = slots.shape
    if rows == 0:
        return
    hashed = tid2eid is not None
    if hashed:
        tmp_w = torch.empty_like(weights)
        tmp_ids = torch.empty_like(ids)
        tmp_slots = torch.empty_like(slots)
        tokens = input_ids.clamp_min(0)
    else:
        tmp_w, tmp_ids, tmp_slots, tokens = weights, ids, slots, input_ids
    fgv.topk_softplus_sqrt(
        tmp_w, tmp_ids, tmp_slots, gating, renormalize, factor, bias, tokens, tid2eid
    )
    tok_arg = input_ids if hashed else slots
    pad_arg = slots if is_padding is None else is_padding
    has_pad = is_padding is not None
    dev_idx = weights.device.index
    gx = (rows * k + 127) // 128
    key = (
        dev_idx,
        weights.dtype,
        ids.dtype,
        slots.dtype,
        tok_arg.dtype,
        pad_arg.dtype,
        (weights.data_ptr() & 15) == 0,
        (ids.data_ptr() & 15) == 0,
        (slots.data_ptr() & 15) == 0,
        (tmp_w.data_ptr() & 15) == 0,
        (tmp_ids.data_ptr() & 15) == 0,
        (tok_arg.data_ptr() & 15) == 0,
        (pad_arg.data_ptr() & 15) == 0,
        rows == 1,
        (rows & 15) == 0,
        k,
        hashed,
        has_pad,
    )
    _FINALIZE_L.launch(
        dev_idx,
        gx,
        1,
        1,
        key,
        weights,
        ids,
        slots,
        tmp_w,
        tmp_ids,
        tok_arg,
        pad_arg,
        rows,
        k,
        hashed,
        has_pad,
        128,
    )
