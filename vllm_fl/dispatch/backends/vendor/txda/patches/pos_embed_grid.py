# Copyright (c) 2026 BAAI. All rights reserved.

"""Interpolate Qwen3-VL vision position embeddings beyond the learned grid.

The Qwen3-VL vision tower owns a learned position table of
``num_position_embeddings`` entries -- for Qwen3.6-35B-A3B that is 2304,
i.e. a 48x48 grid at the 16px patch size.  ``fast_pos_embed_interpolate``
bilinearly resamples that 48x48 table onto the (h, w) patch grid of each
image and lets any grid, including one finer than the table, resample from
the table corners.

vLLM 0.32's fused Triton kernel (``triton_pos_embed_interpolate``) computes
``h_scale = (N - 1) / (h - 1)`` and clamps at ``min(hf + 1, N - 1)``.  On a
grid *finer* than the table that lattice is not the bilinear resample the
eager implementation performs, and the error grows with how far the grid
exceeds the table.  On the adaptation gate this is invisible up to the
table's own resolution: the 512px (32x32) and 768px (48x48) OCR cases pass,
896px (56x56) splits the first token 'V'/'HEL' evenly, and 1024px (64x64)
flips to 'V' -- the model then prints only the second word.

The native implementation ``pos_embed_interpolate_native`` is already in
the upstream module, is pure torch, and is what the eager model computes.
``fast_pos_embed_interpolate`` selects the function at call time, so
swapping the module attribute covers every already-constructed model; the
Kunlunxin backend routes to the native path for the same reason (see
``kunlunxin/patches/vl_compat.py``).

This is a correctness fix, not a performance one: the native path costs a
few ms per prefill image against a multi-second vision encoder pass.
"""

from __future__ import annotations

from vllm.logger import init_logger

logger = init_logger(__name__)

_installed = False


def install_pos_embed_native() -> None:
    """Route Qwen3-VL pos-embed interpolation through the eager implementation."""
    global _installed
    if _installed:
        return

    try:
        import vllm.model_executor.models.qwen3_vl as qwen3_vl_mod
    except ImportError:  # pragma: no cover - model module absent
        logger.debug("pos-embed patch skipped: qwen3_vl module unavailable")
        return

    native_fn = getattr(qwen3_vl_mod, "pos_embed_interpolate_native", None)
    if native_fn is None:
        logger.debug("pos-embed patch skipped: pos_embed_interpolate_native absent")
        return

    qwen3_vl_mod.triton_pos_embed_interpolate = native_fn
    qwen3_vl_mod.HAS_TRITON = False
    _installed = True
    logger.info(
        "Installed TXDA Qwen3-VL pos-embed interpolation (eager; grids finer "
        "than the learned position table)"
    )
