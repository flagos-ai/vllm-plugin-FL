# Copyright (c) 2026 BAAI. All rights reserved.
"""Torch mamba align preprocess for LPU.

``preprocess_mamba_align_fused_kernel`` stores through a mask combined from a
boolean equality test, which the EVAS compiler rejects (``arith.select`` on
i8).  The per-step work is request-scale and maps directly onto torch
gather/scatter over the request slots, so the same two stores run without a
kernel: stage the pre-advance state column and accepted-token bias for the
pre-copy, then advance the state column to the new mamba block and reset the
accepted-token count when the block changed.

Restore condition: hand the launch back to the upstream kernel once the EVAS
Triton backend compiles its masked boolean store, and re-run the contract
probe.
"""

from __future__ import annotations

import torch

from ._patch_utils import rebind, record_binding

_PATCHED = False


def _preprocess(
    idx_mapping: torch.Tensor,
    state_idx: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    src_col: torch.Tensor,
    src_off: torch.Tensor,
    num_reqs: int,
    MAMBA_BLOCK_SIZE: int,
) -> None:
    """Mirror ``preprocess_mamba_align_fused_kernel`` for one batch.

    All operands are tiny ``(max_num_reqs,)`` metadata vectors; running the
    gather/scatter on host copies avoids LPU's int64 ``index_tensor`` asserts
    and ``index_put`` issues on 1-D double-die buffers.
    """
    reqs = idx_mapping[:num_reqs].detach().cpu().long()
    state_h = state_idx.detach().cpu().clone()
    accepted_h = num_accepted_tokens.detach().cpu().clone()
    src_col_h = src_col.detach().cpu().clone()
    src_off_h = src_off.detach().cpu().clone()
    computed_h = num_computed_tokens.detach().cpu()
    qsl_h = query_start_loc[: num_reqs + 1].detach().cpu()

    pre_col = state_h[reqs]
    accepted = accepted_h[reqs]

    # Pre-copy source: the previous running column and the accepted-token bias.
    src_col_h[reqs] = pre_col
    src_off_h[reqs] = torch.clamp(accepted - 1, min=0)

    computed = computed_h[reqs]
    starts = qsl_h[:num_reqs]
    ends = qsl_h[1 : num_reqs + 1]
    after = computed + (ends - starts)
    new_idx = (
        torch.div(after + MAMBA_BLOCK_SIZE - 1, MAMBA_BLOCK_SIZE, rounding_mode="floor")
        - 1
    ).to(state_h.dtype)
    state_h[reqs] = new_idx

    # A crossed boundary restarts the accepted-token count.  Fresh requests
    # (pre-advance column -1) keep it.
    crossed = (pre_col >= 0) & (pre_col != new_idx)
    accepted_h[reqs] = torch.where(crossed, torch.ones_like(accepted), accepted)

    src_col.copy_(src_col_h)
    src_off.copy_(src_off_h)
    state_idx.copy_(state_h)
    num_accepted_tokens.copy_(accepted_h)


class _KernelShim:
    """Stand-in for a ``triton.jit`` kernel: ``kernel[grid](...)``."""

    def __getitem__(self, grid):
        return self

    def __call__(
        self,
        idx_mapping_ptr,
        state_idx_ptr,
        num_computed_tokens_ptr,
        query_start_loc_ptr,
        num_accepted_tokens_ptr,
        src_col_ptr,
        src_off_ptr,
        num_reqs,
        BLOCK_SIZE=None,
        MAMBA_BLOCK_SIZE=None,
    ):
        if num_reqs == 0:
            return
        _preprocess(
            idx_mapping_ptr,
            state_idx_ptr,
            num_computed_tokens_ptr,
            query_start_loc_ptr,
            num_accepted_tokens_ptr,
            src_col_ptr,
            src_off_ptr,
            int(num_reqs),
            int(MAMBA_BLOCK_SIZE),
        )


SHIM = _KernelShim()


def patch_mamba_align() -> None:
    """Replace the align preprocess kernel with the torch contract."""
    if _PATCHED:
        return
    from vllm.v1.worker import mamba_utils

    original = mamba_utils.preprocess_mamba_align_fused_kernel
    if original is SHIM:
        globals()["_PATCHED"] = True
        return
    record_binding(mamba_utils, "preprocess_mamba_align_fused_kernel")
    mamba_utils.preprocess_mamba_align_fused_kernel = SHIM
    rebind({"preprocess_mamba_align_fused_kernel": (original, SHIM)})
    globals()["_PATCHED"] = True
