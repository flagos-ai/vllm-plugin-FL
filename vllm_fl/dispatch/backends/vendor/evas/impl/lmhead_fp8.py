# Copyright (c) 2026 BAAI. All rights reserved.
"""fp8 head backend for the lm_head fp8 patch (``patches/lmhead_fp8.py``).

Contract fixed by the patch: ``build(w) -> (w_fp8, scales)`` and
``matmul(x2d, w_fp8, scales) -> x2d @ w_fp8.T`` in bf16, both pure functions
of their inputs.  Semantics are the production W8A8 ones: 128x128 blocks with
``scale = amax / 448`` fp32 and E4M3 bytes via ``_encode_e4m3`` (no integer
round; see ``_e4m3.py``).  A failed ``kernel_supported`` predicate dequants and
contracts in bf16 instead of raising, so ``matmul`` stays total.

"""

from __future__ import annotations

import logging

import torch

# Weight/activation encoders are platform-local (vendor/evas/local/, 02doc
# §12.5); the old ``flag_gems.fused._e4m3`` fallback was a dead path -- core
# has no such module. The probe and its capability check are framework-owned
# (``impl/fp8_methods.py``): a FlagGems tree that ships only the op surface
# still resolves, and a tree without the op keeps W8A16 via
# ``kernel_supported() -> False``.
from ..local.e4m3 import _encode_e4m3, dequant_e4m3, quant_act_per_block

try:
    from flag_gems import w8a8_block_fp8_matmul

    from .fp8_methods import as_fp8_operand, kernel_supported
except ImportError:  # pragma: no cover
    from flag_gems import w8a8_block_fp8_matmul

    def kernel_supported(*_args) -> bool:
        return False

    def as_fp8_operand(t):
        return t

logger = logging.getLogger(__name__)

_BLOCK = 128
_FP8_MAX = 448.0
# quant_act_per_block floors the group amax at the same value, so an
# all-zero block cannot divide by zero on either side.
_EPS = 1e-10

__all__ = ["build", "matmul"]

# Rows per build chunk: each fp32 temporary inside the chunk is then
# chunk * k * 4 bytes (16384 x 5120 = 335 MB).  Quantizing the whole
# [248320, 5120] head at once peaked at ~16 GiB of fp32 intermediates and
# OOMed the 48 GiB device -- the fp32 cast, the divide and the e4m3 encoder
# each materialise a full-size tensor.
_CHUNK_ROWS = 128 * _BLOCK


def build(linear_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-quantize a bf16 linear weight to uint8 E4M3 + fp32 block scales.

    One scale per 128x128 block (``amax / 448``, fp32, no power-of-two
    rounding) -- the layout ``kernel_supported`` and the vendored kernel
    assert, and the same arithmetic the activation side applies, so weight
    and activation scales are interchangeable in the kernel contract.
    Raises on anything but a 2-D bf16 weight with both dims divisible by
    128 instead of silently taking a ragged layout.  Runs in row chunks to
    bound the fp32 temporaries (see ``_CHUNK_ROWS``); the arithmetic is
    block-local so chunking cannot change the result.
    """
    w = linear_weight
    if w.dim() != 2 or w.dtype != torch.bfloat16:
        raise ValueError(
            f"lmhead fp8 build: need a 2-D bf16 weight, got "
            f"{tuple(w.shape)} {w.dtype}"
        )
    n, k = w.shape
    if n % _BLOCK or k % _BLOCK:
        raise ValueError(
            f"lmhead fp8 build: shape {tuple(w.shape)} not divisible by "
            f"block {_BLOCK}"
        )
    w_u8 = torch.empty((n, k), dtype=torch.uint8, device=w.device)
    scales = torch.empty(
        (n // _BLOCK, k // _BLOCK), dtype=torch.float32, device=w.device
    )
    for n0 in range(0, n, _CHUNK_ROWS):
        n1 = min(n0 + _CHUNK_ROWS, n)
        wf = w[n0:n1].to(torch.float32).view(
            (n1 - n0) // _BLOCK, _BLOCK, k // _BLOCK, _BLOCK
        )
        amax = wf.abs().amax(dim=(1, 3), keepdim=True).clamp_min(_EPS)
        scale = amax / _FP8_MAX  # [rows//128, 1, k//128, 1] fp32
        wf.div_(scale).clamp_(-_FP8_MAX, _FP8_MAX)
        w_u8[n0:n1] = _encode_e4m3(wf.reshape(n1 - n0, k))
        scales[n0 // _BLOCK : n1 // _BLOCK] = scale.reshape(
            (n1 - n0) // _BLOCK, k // _BLOCK
        )
    return w_u8, scales


# Announced per (rows, k), not once per process: prefill and decode are
# different shapes, and kernel_supported is shape dependent. A single flag
# would let a prefill call print "kernel" while every decode step took the
# fallback -- exactly the silent regression the line exists to catch.
_path_announced: set[tuple[int, int]] = set()


def _dequant_fallback(x_u8, x_s, w_fp8, scales):
    """Contract without the kernel: dequant both operands, multiply in bf16.

    Used when the framework probe declines the call. A FlagGems tree that
    ships only the kernel asserts instead of dequantising, so the fallback has
    to live here for ``matmul`` to stay total.
    """
    k = int(x_u8.shape[-1])
    n = int(w_fp8.shape[0])
    x = dequant_e4m3(x_u8).reshape(-1, k // _BLOCK, _BLOCK)
    x = (x * x_s.reshape(-1, k // _BLOCK).unsqueeze(-1)).reshape(-1, k)
    w = dequant_e4m3(w_fp8).reshape(n // _BLOCK, _BLOCK, k // _BLOCK, _BLOCK)
    w = (w * scales.reshape(n // _BLOCK, 1, k // _BLOCK, 1)).reshape(n, k)
    out = torch.einsum("mk,nk->mn", x.to(torch.bfloat16), w.to(torch.bfloat16))
    return out.reshape(*x_u8.shape[:-1], n)


def matmul(x2d: torch.Tensor, w_fp8: torch.Tensor,
           scales: torch.Tensor) -> torch.Tensor:
    """Quantize ``x2d`` per (token, 128-block) and run the block-fp8 GEMM.

    The first call logs which path the GEMM took (``kernel`` or
    ``dequant-fallback``).  The fallback is correct but slow; an A/B run must
    show the ``kernel`` line, otherwise it silently measured bf16-contraction
    speed while reporting fp8.
    """
    x = x2d if x2d.is_contiguous() else x2d.contiguous()
    x_u8, x_s = quant_act_per_block(x, _BLOCK)
    supported = kernel_supported(x_u8, w_fp8, x_s, scales, [_BLOCK, _BLOCK])
    shape = (int(x.shape[0]), int(x.shape[1]))
    if shape not in _path_announced:
        _path_announced.add(shape)
        logger.info("[lmhead-fp8-impl] matmul path: %s (rows=%d, k=%d)",
                    "kernel" if supported else "dequant-fallback",
                    shape[0], shape[1])
    if not supported:
        return _dequant_fallback(x_u8, x_s, w_fp8, scales)
    return w8a8_block_fp8_matmul(
        as_fp8_operand(x_u8), as_fp8_operand(w_fp8), x_s, scales,
        [_BLOCK, _BLOCK], output_dtype=torch.bfloat16,
    )
