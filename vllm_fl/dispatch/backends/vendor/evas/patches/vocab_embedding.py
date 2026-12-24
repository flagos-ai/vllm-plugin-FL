# Copyright (c) 2026 BAAI. All rights reserved.
"""LPU-safe ``get_masked_input_and_mask`` for TP>1 ``VocabParallelEmbedding``.

The upstream device pointwise comparisons crash the LPU driver when multiple TP
workers execute them concurrently, while a host ``.cpu()`` round-trip blocks
stream execution and breaks ``LPUGraph`` capture.  Running the masking in a
single int32 Triton kernel on LPU keeps TP>1 embedding lookup fully on-device,
sync-free, and capture-safe, while preserving the host fallback for non-LPU
tensors or out-of-int32-range bounds.
"""

from __future__ import annotations

import torch

from vllm.model_executor.layers import vocab_parallel_embedding as _vpe_mod

from ._patch_utils import record_binding

_ORIG_GET_MASKED = None
_PATCHED = False
_VOCAB_MASK_KERNEL = None

_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1


def _get_vocab_mask_kernel():
    global _VOCAB_MASK_KERNEL
    if _VOCAB_MASK_KERNEL is not None:
        return _VOCAB_MASK_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _vocab_mask_kernel(
        inp_ptr,
        out_ptr,
        mask_ptr,
        n_elements,
        org_start,
        org_end,
        added_start,
        added_end,
        added_offset,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements
        val = tl.load(inp_ptr + offs, mask=m, other=0).to(tl.int32)
        in_org = (val >= org_start) & (val < org_end)
        in_add = (val >= added_start) & (val < added_end)
        valid = in_org | in_add
        z = tl.zeros((BLOCK,), dtype=tl.int32)
        offset = tl.where(
            in_org, z + org_start, tl.where(in_add, z + added_offset, z)
        )
        masked_val = tl.where(valid, val - offset, z)
        tl.store(out_ptr + offs, masked_val.to(out_ptr.dtype.element_ty), mask=m)
        tl.store(mask_ptr + offs, tl.where(valid, z, z + 1).to(tl.int8), mask=m)

    _VOCAB_MASK_KERNEL = _vocab_mask_kernel
    return _VOCAB_MASK_KERNEL


def _can_use_triton_vocab_mask(
    input_: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> bool:
    if input_.device.type != "lpu":
        return False
    if input_.dtype not in (torch.int32, torch.int64):
        return False
    added_offset = (
        added_vocab_start_index
        - (org_vocab_end_index - org_vocab_start_index)
        - num_org_vocab_padding
    )
    return all(
        _I32_MIN <= v <= _I32_MAX
        for v in (
            org_vocab_start_index,
            org_vocab_end_index,
            added_vocab_start_index,
            added_vocab_end_index,
            added_offset,
        )
    )


def _triton_get_masked_input_and_mask(
    input_: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``VocabParallelEmbedding`` local IDs and out-of-range mask on LPU."""
    import triton

    flat = input_.reshape(-1)
    if not flat.is_contiguous() or flat.storage_offset() != 0:
        flat = flat.contiguous()
    # EVAS Triton device pointers lower i64 to 32-bit element storage, so
    # convert int64 token IDs to int32 on-device before launching the kernel.
    flat_i32 = flat if flat.dtype == torch.int32 else flat.to(torch.int32)
    n = flat_i32.numel()
    out_i32 = torch.empty_like(flat_i32)
    mask_i8 = torch.empty(n, dtype=torch.int8, device=flat.device)
    if n > 0:
        added_offset = (
            added_vocab_start_index
            - (org_vocab_end_index - org_vocab_start_index)
            - num_org_vocab_padding
        )
        block = 256
        kernel = _get_vocab_mask_kernel()
        kernel[(triton.cdiv(n, block),)](
            flat_i32,
            out_i32,
            mask_i8,
            n,
            int(org_vocab_start_index),
            int(org_vocab_end_index),
            int(added_vocab_start_index),
            int(added_vocab_end_index),
            int(added_offset),
            BLOCK=block,
            num_warps=1,
            num_stages=1,
        )
    out = out_i32 if input_.dtype == torch.int32 else out_i32.to(input_.dtype)
    return out.view(input_.shape), mask_i8.view(torch.bool).view(input_.shape)


def _lpu_get_masked_input_and_mask(
    input_: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``get_masked_input_and_mask`` via Triton on LPU, with host fallback."""
    if _can_use_triton_vocab_mask(
        input_,
        org_vocab_start_index,
        org_vocab_end_index,
        num_org_vocab_padding,
        added_vocab_start_index,
        added_vocab_end_index,
    ):
        return _triton_get_masked_input_and_mask(
            input_,
            org_vocab_start_index,
            org_vocab_end_index,
            num_org_vocab_padding,
            added_vocab_start_index,
            added_vocab_end_index,
        )
    orig = _ORIG_GET_MASKED or _vpe_mod.get_masked_input_and_mask
    masked_host, mask_host = orig(
        input_.cpu(),
        org_vocab_start_index,
        org_vocab_end_index,
        num_org_vocab_padding,
        added_vocab_start_index,
        added_vocab_end_index,
    )
    return masked_host.to(device=input_.device), mask_host.to(device=input_.device)


def patch_vocab_embedding() -> None:
    """Replace ``get_masked_input_and_mask`` with the capture-safe LPU wrapper."""
    global _ORIG_GET_MASKED
    if _PATCHED:
        return
    _ORIG_GET_MASKED = _vpe_mod.get_masked_input_and_mask
    record_binding(_vpe_mod, "get_masked_input_and_mask")
    _vpe_mod.get_masked_input_and_mask = _lpu_get_masked_input_and_mask
    globals()["_PATCHED"] = True
