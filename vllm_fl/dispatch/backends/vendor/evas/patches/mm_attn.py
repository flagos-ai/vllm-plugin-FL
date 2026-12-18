# Copyright (c) 2026 BAAI. All rights reserved.
"""Explicit attention for the multimodal encoder on the LPU.

The vision tower reaches attention through
``vllm.v1.attention.ops.vit_attn_wrappers.apply_sdpa``. Both upstream routes
are unusable on the LPU:

* with FlagGems enabled, ``F.scaled_dot_product_attention`` maps to the
  ``_attn_fwd_kernel`` Triton kernel, which compiles and then hangs the device;
* with that operator removed from the FlagGems list, the native torch SDPA
  rejects the call with ``RuntimeError: ParaCheck is fail``.

This patch replaces ``apply_sdpa`` with a flash-first implementation: the EVAS
flash kernel (``flash_attention_forward`` -> ``mha_fwd``) covers non-causal
BSHD inputs in fp16/bf16, verified on ViT-scale shapes. The implementation is
chosen from public API + tensor metadata before any kernel runs; shapes and
dtypes outside that contract take the same maths written from primitives
(``matmul``/``softmax``), and a kernel that fails after being selected
propagates. The host logic of the wrapper (``torch_sdpa_wrapper``) is
untouched.

Retire this patch once ``F.scaled_dot_product_attention`` reaches the flash
kernel on the LPU; the wrapper then no longer needs to redirect.
"""

from __future__ import annotations

import logging
import math

import torch

from ._patch_utils import is_patched, mark_patched, record_binding

logger = logging.getLogger(__name__)

_APPLIED = False

# The fp32 score matrix is heads x seq_q x seq_k x 4 bytes when computed in one
# shot. On a vision tower that is ~1 GiB, which does not fit next to a 35B
# checkpoint on a 48 GiB card (observed as an LPU malloc failure inside the
# first multimodal request). Chunk over heads so the peak stays bounded.
SCORES_BUDGET_BYTES = 256 << 20

_FLASH_DTYPES = (torch.float16, torch.bfloat16)


def _load_flash_forward():
    """Return the public FlagGems flash forward for this device, or ``None``."""
    try:
        # Public top-level binding; FlagGems vendor dispatch overrides it with
        # the EVAS implementation on LPU (flag_gems.ops.attention stays generic).
        from flag_gems import flash_attention_forward
    except Exception:  # noqa: BLE001 - optional dependency behind a flag
        return None
    return flash_attention_forward


def _flash_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor | None:
    """Attention over BSHD inputs through the EVAS flash kernel, or ``None``."""
    flash = _load_flash_forward()
    if flash is None:
        return None

    # mha_fwd carries the outer strides into the kernel and only requires a
    # unit last-dim stride, so sliced varlen chunks are passed as views; a
    # blanket contiguous() would copy every chunk through the slow transpose
    # kernel during multimodal profiling.
    def _unit_last(t):
        return t if t.stride(-1) == 1 else t.contiguous()

    # Prefer flash over SDPA: the EVAS SDPA route lands on _attn_fwd_kernel,
    # which hangs the device.
    out = flash(
        _unit_last(q),
        _unit_last(k),
        _unit_last(v),
        None,  # cumulative_sequence_length_q
        None,  # cumulative_sequence_length_k
        None,  # max_q
        None,  # max_k
        0.0,  # dropout_p
        False,  # is_causal
        False,  # return_debug_mask
        scale=scale,
        window_size_left=-1,
        window_size_right=-1,
        # Split-KV corrupts vision features when TP>1 cuts the head count
        # (e.g. 4 heads at TP=4) and an image chunk is short (seqlen <= 384):
        # mha_fwd then writes BHSD partials into the BSHD output buffer.
        # Measured max_diff=0.34 at B=1, S=256, H=4, D=72; disable it.
        disable_splitkv=True,
    )[0]
    return out


def _auto_chunks(q: torch.Tensor, k: torch.Tensor) -> tuple[int, int]:
    """Return ``(head_chunk, query_chunk)`` whose fp32 scores fit the budget.

    The peak is one ``batch x heads x query_chunk x seq_k`` fp32 score block,
    so the budget divides by the real batch and sequence sizes instead of a
    single head's matrix.  Both dimensions are chunked; a shape that cannot
    fit even one query row of one head across the batch is rejected instead
    of being allocated past the budget.
    """
    batch, heads, q_seq, _ = q.shape
    k_seq = k.shape[-2]
    if batch <= 0 or heads <= 0 or q_seq <= 0 or k_seq <= 0:
        raise ValueError(
            f"invalid attention shape B={batch} H={heads} q={q_seq} k={k_seq}"
        )
    row_bytes = k_seq * 4
    planes = SCORES_BUDGET_BYTES // (batch * row_bytes)
    if planes < 1:
        raise ValueError(
            "attention score matrix exceeds the fp32 budget: "
            f"B={batch} K={k_seq} needs {batch * row_bytes} bytes per query row, "
            f"budget {SCORES_BUDGET_BYTES}"
        )
    query_chunk = min(q_seq, planes)
    head_chunk = max(1, min(heads, planes // query_chunk))
    return head_chunk, query_chunk


def _manual_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """Attention over ``(batch, seq, heads, head_dim)`` inputs."""
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    if enable_gqa and k.shape[1] != q.shape[1]:
        repeat = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    dtype = q.dtype
    qf, kf, vf = q.float(), k.float(), v.float()
    head_chunk, query_chunk = _auto_chunks(qf, kf)
    if head_chunk >= qf.shape[1] and query_chunk >= qf.shape[-2]:
        scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
        output = torch.matmul(torch.softmax(scores, dim=-1), vf).to(dtype)
        return output.transpose(1, 2)
    head_chunks = []
    for h0 in range(0, qf.shape[1], head_chunk):
        qc_all = qf[:, h0 : h0 + head_chunk]
        kc = kf[:, h0 : h0 + head_chunk]
        vc = vf[:, h0 : h0 + head_chunk]
        query_chunks = []
        for s0 in range(0, qc_all.shape[-2], query_chunk):
            qc = qc_all[..., s0 : s0 + query_chunk, :]
            scores = torch.matmul(qc, kc.transpose(-1, -2)) * scale
            query_chunks.append(torch.matmul(torch.softmax(scores, dim=-1), vc))
        head_chunks.append(torch.cat(query_chunks, dim=-2))
    output = torch.cat(head_chunks, dim=1).to(dtype)
    return output.transpose(1, 2)


_FLASH_PROBED = False
_FLASH_FORWARD = None


def _flash_available() -> bool:
    global _FLASH_PROBED, _FLASH_FORWARD
    if not _FLASH_PROBED:
        _FLASH_PROBED = True
        _FLASH_FORWARD = _load_flash_forward()
    return _FLASH_FORWARD is not None


def _flash_eligible(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    enable_gqa: bool,
) -> bool:
    """Select the flash implementation from public API + tensor metadata.

    The choice is made before any kernel runs: same device/dtype for q/k/v,
    rank-4 BSHD, matching batch/head/last-dims and the GQA ratio the kernel
    supports.  A launch failure after selection is a real fault and is left to
    propagate rather than retried through a second implementation.
    """
    if not _flash_available():
        return False
    if q.device.type != "lpu" or q.dim() != 4:
        return False
    if q.dtype not in _FLASH_DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    if k.dim() != 4 or v.dim() != 4:
        return False
    if q.shape[0] != k.shape[0] or k.shape[0] != v.shape[0]:
        return False
    if k.shape[1] != v.shape[1]:
        return False
    if k.shape[2] != v.shape[2]:
        return False
    if q.shape[-1] != k.shape[-1] or k.shape[-1] != v.shape[-1]:
        return False
    return q.shape[2] == k.shape[2] or (enable_gqa and q.shape[2] % k.shape[2] == 0)


def _install_vit_attn(module) -> bool:
    """Replace ``apply_sdpa`` on a ``vit_attn_wrappers``-like module."""
    original = getattr(module, "apply_sdpa", None)
    if original is None:
        return False
    if is_patched(original, "_lpu_attn_patch"):
        return True

    def apply_sdpa(q, k, v, scale=None, enable_gqa=False):
        # Implementation choice is made from tensor metadata before any kernel
        # starts; a selected kernel that then fails propagates (the device may
        # already hold partial state, so re-running the maths is not safe).
        if _flash_eligible(q, k, v, enable_gqa):
            out = _flash_sdpa(q, k, v, scale=scale)
            if out is not None:
                return out
        return _manual_sdpa(q, k, v, scale=scale, enable_gqa=enable_gqa)

    mark_patched(apply_sdpa, "_lpu_attn_patch")
    record_binding(module, "apply_sdpa")
    module.apply_sdpa = apply_sdpa
    return True


def patch_mm_attn() -> bool:
    """Route ViT attention through the flash kernel with an explicit fallback."""
    global _APPLIED
    if _APPLIED:
        return True
    from vllm.platforms import current_platform

    if current_platform.device_type != "lpu":
        return False
    try:
        from vllm.v1.attention.ops import vit_attn_wrappers
    except ImportError:
        logger.debug("mm_attn: vit_attn_wrappers is absent, nothing to patch")
        return False
    if not _install_vit_attn(vit_attn_wrappers):
        logger.debug("mm_attn: apply_sdpa layout changed, keeping upstream")
        return False
    _APPLIED = True
    return True
