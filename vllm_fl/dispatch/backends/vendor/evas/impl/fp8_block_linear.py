# Copyright (c) 2026 BAAI. All rights reserved.
"""Block-scaled FP8 linear kernel backed by the evas W8A8 Triton GEMM.

vLLM 0.32 selects a block-scaled FP8 kernel from a per-platform table that
carries no LPU entry, so an FP8 block-quant checkpoint cannot build its linear
layers.  This adapter subclasses the generic kernel and implements only the
GEMM hook: the activation is quantized per (token, block) with the evas
quantizer, both operands are presented as the fp8 container the Triton `tl.dot`
loads, and the evas `w8a8_block_fp8_matmul` runs the block-scaled GEMM.  Weight
loading and the (N, K) weight layout stay upstream's, so no checkpoint or
quant-config change is involved.
"""

from __future__ import annotations

import logging

import torch

try:
    from vllm.model_executor.kernels.linear.fp8.block_base import Fp8BlockLinearKernel
except ImportError:  # vLLM 0.32
    from vllm.model_executor.kernels.linear import Fp8BlockScaledMMLinearKernel as Fp8BlockLinearKernel

from ..local.e4m3 import dequant_e4m3, quant_act_per_block
from ..local.gems_ops import get_gems_op

logger = logging.getLogger(__name__)

_BLOCK = 128
_FP8_MAX = 448.0

# E4M3 byte containers the kernel call accepts: the evas quantizer hands out
# uint8 (LPU has no usable fp8 cast) while the loaded weight is native fp8.
_FP8_CONTAINERS = (torch.uint8, torch.float8_e4m3fn)

_FALLBACK_WARNED = False


def as_fp8_operand(t: torch.Tensor) -> torch.Tensor:
    """View E4M3 bytes as the dtype the kernel's ``tl.dot`` loads."""
    if t.dtype == torch.uint8:
        return t.view(torch.float8_e4m3fn)
    return t


def kernel_supported(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    block_size: list[int] | tuple[int, int],
) -> bool:
    """Whether the evas W8A8 kernel can run this call.

    Mirrors the kernel's own asserts -- 128x128 block grid, 128-aligned N/K,
    unit last-dim strides, matching scale grids -- so the fallback below is
    chosen before the op is reached rather than by catching its assertion.
    """
    if list(block_size) != [_BLOCK, _BLOCK]:
        return False
    if B.dim() != 2 or A.dim() < 2:
        return False
    if A.dtype not in _FP8_CONTAINERS or B.dtype not in _FP8_CONTAINERS:
        return False
    if not A.is_contiguous():
        return False
    n, k = B.shape
    if n % _BLOCK or k % _BLOCK or A.shape[-1] % _BLOCK:
        return False
    if A.shape[-1] != k or A.shape[:-1] != As.shape[:-1]:
        return False
    if A.stride(-1) != 1 or B.stride(-1) != 1:
        return False
    if As.shape[-1] != k // _BLOCK:
        return False
    return tuple(Bs.shape) == (n // _BLOCK, k // _BLOCK)


def _scale_grid(size: int, block: int) -> int:
    return (size + block - 1) // block


def _dequant_reference(
    A_u8: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    block: tuple[int, int],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Torch W8A8 substitute for shapes the Triton kernel declines.

    Dequantizes the activation and weight bytes with their block scales and
    runs a plain matmul.  It keeps the W8A8 arithmetic of the kernel -- the
    activation is quantized, not passed through as bf16 -- so an unsupported
    layer shape degrades in speed rather than in numerics.

    The scale grid is expanded with the checkpoint's own block shape and the
    result is returned in the layer's configured output dtype; a grid that
    does not match that block shape means the weight format cannot be inferred
    from the module configuration, so the call is rejected instead of being
    silently run with the wrong boundaries.
    """
    block_rows, block_cols = block
    n, k = B.shape
    if block_rows <= 0 or block_cols <= 0:
        raise ValueError(f"invalid FP8 block shape {block}")
    if As.shape[-1] != _scale_grid(k, block_cols):
        raise ValueError(
            "FP8 activation scale grid "
            f"{tuple(As.shape)} does not match block {block} for K={k}"
        )
    if tuple(Bs.shape) != (_scale_grid(n, block_rows), _scale_grid(k, block_cols)):
        raise ValueError(
            "FP8 weight scale grid "
            f"{tuple(Bs.shape)} does not match block {block} for N={n}, K={k}"
        )
    a_scale = As.to(torch.float32).repeat_interleave(block_cols, dim=-1)[..., :k]
    w_scale = (
        Bs.to(torch.float32)
        .repeat_interleave(block_rows, 0)
        .repeat_interleave(block_cols, 1)[:n, :k]
    )
    a = dequant_e4m3(A_u8) * a_scale
    w = dequant_e4m3(B) * w_scale
    # ``torch.matmul`` on purpose, not ``@``: the gemm patch rebinds the
    # module attribute, while the operator form reaches LPU's broken native
    # mm and returns garbage.
    return torch.matmul(a, w.t()).to(out_dtype)


class EvasFp8BlockScaledMMLinearKernel(Fp8BlockLinearKernel):
    """Block-scaled FP8 linear kernel served by the evas W8A8 Triton GEMM."""

    # The activation quantizer is invoked here rather than by the base class:
    # upstream's group-quant body is the CUDA Triton kernel, and on LPU the
    # evas quantizer owns the (uint8 bytes, fp32 block scale) contract.
    apply_input_quant = False

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return True, None

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        block = [self.weight_group_shape.row, self.weight_group_shape.col]
        x = A if A.is_contiguous() else A.contiguous()
        q_u8, a_scale = quant_act_per_block(x, block[1], _FP8_MAX)
        if not kernel_supported(q_u8, B, a_scale, Bs, block):
            if not _FALLBACK_WARNED:
                globals()["_FALLBACK_WARNED"] = True
                logger.warning(
                    "evas W8A8 kernel declined A=%s B=%s block=%s; using the "
                    "torch W8A8 reference for this and later such layers",
                    tuple(A.shape),
                    tuple(B.shape),
                    block,
                )
            return _dequant_reference(
                q_u8,
                B,
                a_scale,
                Bs,
                (block[0], block[1]),
                self.config.out_dtype or torch.bfloat16,
            )
        return get_gems_op("w8a8_block_fp8_matmul")(
            as_fp8_operand(q_u8),
            as_fp8_operand(B),
            a_scale,
            Bs,
            block,
            output_dtype=self.config.out_dtype,
        )
