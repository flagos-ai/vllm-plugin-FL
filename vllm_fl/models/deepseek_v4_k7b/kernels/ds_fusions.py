# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""MetaX V16/V19 vocabulary and SwiGLU replacements (v2 direct CompiledKernel.run)."""

import inspect
import sys

import torch
import triton
import triton.language as tl
from ds_triton_fast import FastTritonKernel


@triton.jit
def dsv4_vocab_shard_mask_kernel(
    IDS,
    LOCAL,
    MASK,
    N,
    ORG_START: tl.constexpr,
    ORG_END: tl.constexpr,
    ADD_START: tl.constexpr,
    ADD_END: tl.constexpr,
    PADDING: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(IDS + i, mask=i < N, other=0).to(tl.int64)
    org = (token >= ORG_START) & (token < ORG_END)
    added = (token >= ADD_START) & (token < ADD_END)
    offset = tl.where(org, ORG_START, 0).to(tl.int64)
    offset += tl.where(added, ADD_START - (ORG_END - ORG_START) - PADDING, 0).to(
        tl.int64
    )
    tl.store(LOCAL + i, tl.where(org | added, token - offset, 0), mask=i < N)
    tl.store(MASK + i, ~(org | added), mask=i < N)


_VOCAB_L = FastTritonKernel(dsv4_vocab_shard_mask_kernel, num_warps=4)


def get_masked_input_and_mask(
    input_,
    org_vocab_start_index,
    org_vocab_end_index,
    num_org_vocab_padding,
    added_vocab_start_index,
    added_vocab_end_index,
):
    if input_.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"expected integer token IDs, got {input_.dtype}")
    tokens = input_ if input_.is_contiguous() else input_.contiguous()
    local = torch.empty(tokens.shape, dtype=torch.int64, device=tokens.device)
    masked = torch.empty(tokens.shape, dtype=torch.bool, device=tokens.device)
    size = tokens.numel()
    if size:
        dev_idx = tokens.device.index
        key = (
            dev_idx,
            tokens.dtype,
            (tokens.data_ptr() & 15) == 0,
            (local.data_ptr() & 15) == 0,
            (masked.data_ptr() & 15) == 0,
            size == 1,
            (size & 15) == 0,
            org_vocab_start_index,
            org_vocab_end_index,
            added_vocab_start_index,
            added_vocab_end_index,
            num_org_vocab_padding,
        )
        _VOCAB_L.launch(
            dev_idx,
            (size + 255) // 256,
            1,
            1,
            key,
            tokens,
            local,
            masked,
            size,
            org_vocab_start_index,
            org_vocab_end_index,
            added_vocab_start_index,
            added_vocab_end_index,
            num_org_vocab_padding,
            256,
        )
    return local, masked


@triton.jit
def dsv4_swiglu_clamp_kernel(
    X,
    Y,
    IDS,
    EXPERTS,
    ROWS,
    D: tl.constexpr,
    XS0,
    XS1,
    YS0,
    YS1,
    LIMIT: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    CLAMP: tl.constexpr,
    CHECK_IDS: tl.constexpr,
    MAP_EXPERT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    flat = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = flat // D, flat % D
    mask = row < ROWS
    if CHECK_IDS:
        expert = tl.load(IDS + row, mask=mask, other=-1)
        mask &= expert >= 0
        if MAP_EXPERT:
            local = tl.load(EXPERTS + expert, mask=mask, other=-1)
            mask &= local >= 0
    gate = tl.load(X + row * XS0 + col * XS1, mask=mask, other=0).to(tl.float32)
    up = tl.load(X + row * XS0 + (D + col) * XS1, mask=mask, other=0).to(tl.float32)
    if CLAMP:
        gate = tl.where(gate != gate, gate, tl.minimum(gate, LIMIT))
        up = tl.where(up != up, up, tl.minimum(tl.maximum(up, -LIMIT), LIMIT))
    y = (gate * tl.sigmoid(ALPHA * gate)) * (up + BETA)
    tl.store(Y + row * YS0 + col * YS1, y, mask=mask)


_SWIGLU_L = FastTritonKernel(dsv4_swiglu_clamp_kernel, num_warps=4)


def _swiglu(out, x, limit, alpha, beta, clamp, ids=None, expert_map=None):
    rows, width = x.shape
    d = width // 2
    if width % 2 or out.shape != (rows, d):
        raise ValueError("SwiGLU expects [rows, 2*d] input and [rows, d] output")
    if not rows or not d:
        return
    if ids is not None and ids.numel() != rows:
        raise ValueError("one route id required per expert-output row")
    ids_arg = x if ids is None else (ids if ids.is_contiguous() else ids.contiguous())
    exp_arg = (
        x
        if expert_map is None
        else (expert_map if expert_map.is_contiguous() else expert_map.contiguous())
    )
    xs0, xs1 = x.stride()
    ys0, ys1 = out.stride()
    check_ids = ids is not None
    map_exp = check_ids and expert_map is not None
    dev_idx = x.device.index
    gx = (rows * d + 511) // 512
    key = (
        dev_idx,
        x.dtype,
        out.dtype,
        ids_arg.dtype,
        exp_arg.dtype,
        (x.data_ptr() & 15) == 0,
        (out.data_ptr() & 15) == 0,
        (ids_arg.data_ptr() & 15) == 0,
        (exp_arg.data_ptr() & 15) == 0,
        rows == 1,
        (rows & 15) == 0,
        d,
        xs0 == 1,
        (xs0 & 15) == 0,
        xs1 == 1,
        (xs1 & 15) == 0,
        ys0 == 1,
        (ys0 & 15) == 0,
        ys1 == 1,
        (ys1 & 15) == 0,
        limit,
        alpha,
        beta,
        clamp,
        check_ids,
        map_exp,
    )
    _SWIGLU_L.launch(
        dev_idx,
        gx,
        1,
        1,
        key,
        x,
        out,
        ids_arg,
        exp_arg,
        rows,
        d,
        xs0,
        xs1,
        ys0,
        ys1,
        limit,
        alpha,
        beta,
        clamp,
        check_ids,
        map_exp,
        512,
    )


def swiglu_limit_func(output, input, swiglu_limit=0.0, topk_ids=None, expert_map=None):
    _swiglu(
        output, input, swiglu_limit, 1.0, 0.0, swiglu_limit > 0, topk_ids, expert_map
    )


def shared_swiglu(self, x):
    d = x.shape[-1] // 2
    out = torch.empty((*x.shape[:-1], d), dtype=x.dtype, device=x.device)
    if x.numel():
        _swiglu(
            out.view(-1, d),
            x.reshape(-1, 2 * d),
            self.swiglu_limit,
            self.alpha,
            self.beta,
            True,
        )
    return out


def _replace_aliases(owner, name, replacement):
    original = getattr(owner, name)
    if original is replacement:
        return
    for module_name, module in list(sys.modules.items()):
        if module is None or not module_name.startswith(("vllm.", "vllm_metax.")):
            continue
        for alias, value in list(vars(module).items()):
            if value is original:
                setattr(module, alias, replacement)


def install(group):
    if group == "vocab":
        from vllm.model_executor.layers import vocab_parallel_embedding as vocab

        if len(inspect.signature(vocab.get_masked_input_and_mask).parameters) != 6:
            raise ValueError("unrecognized TP vocabulary masking ABI")
        _replace_aliases(vocab, "get_masked_input_and_mask", get_masked_input_and_mask)
    elif group == "swiglu":
        from vllm.model_executor.layers import activation
        from vllm.model_executor.layers.fused_moe import utils

        params = list(inspect.signature(utils.swiglu_limit_func).parameters)
        if params not in (
            ["output", "input", "swiglu_limit"],
            list(inspect.signature(swiglu_limit_func).parameters),
        ):
            raise ValueError(f"unrecognized expert SwiGLU ABI: {params}")
        swiglu_limit_func.__signature__ = inspect.signature(utils.swiglu_limit_func)
        _replace_aliases(utils, "swiglu_limit_func", swiglu_limit_func)
        cls = activation.SiluAndMulWithClamp
        cls.forward = shared_swiglu
        cls.forward_native = shared_swiglu
