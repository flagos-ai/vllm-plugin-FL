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

import torch

from vllm.model_executor.kernels.linear import Fp8BlockScaledMMLinearKernel

from ..local.gems_ops import get_gems_op

_BLOCK = 128
_FP8_MAX = 448.0

# E4M3 byte containers the kernel call accepts: the evas quantizer hands out
# uint8 (LPU has no usable fp8 cast) while the loaded weight is native fp8.
_FP8_CONTAINERS = (torch.uint8, torch.float8_e4m3fn)

_ACT_QUANT_OP = None


def _act_quant_op():
    """Resolve the Evas Triton block quantizer once (fail loudly if absent)."""
    global _ACT_QUANT_OP
    if _ACT_QUANT_OP is None:
        _ACT_QUANT_OP = get_gems_op("per_token_group_quant_fp8")
    return _ACT_QUANT_OP


def _require_supported(A: torch.Tensor, block: int, fp8_max: float) -> None:
    """Validate the fixed Evas Triton block-quant contract."""
    if block <= 0:
        raise ValueError(f"quant block must be > 0, got {block}")
    if A.shape[-1] % block:
        raise ValueError(f"K={A.shape[-1]} is not divisible by quant block {block}")
    if fp8_max != 448.0:
        raise ValueError(
            f"Evas Triton block quant requires fp8_max=448.0, got {fp8_max}"
        )
    if A.dtype != torch.bfloat16:
        raise TypeError(
            f"Evas Triton block quant requires bfloat16 activations, got {A.dtype}"
        )
    if A.dim() not in (2, 3):
        raise ValueError(
            f"Evas Triton block quant requires a 2-D or 3-D input, got {A.dim()}-D"
        )
    if A.stride(-1) != 1:
        raise ValueError("Evas Triton block quant requires a unit last-dim stride")
    if A.device.type != "lpu":
        raise RuntimeError(
            "Evas Triton block quant requires LPU tensors, got "
            f"device type {A.device.type!r}"
        )


def quant_act_per_block(
    A: torch.Tensor, block: int = 128, fp8_max: float = 448.0, eps: float = 1e-10
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-(token, block) FP8 E4M3 activation quant (uint8 + fp32 scale).

    Only the Evas Triton ``per_token_group_quant_fp8`` kernel is used; the
    former torch encoder/decoder and per-block torch fallback were retired.
    Callers must provide an LPU bfloat16 [..., K] tensor with K divisible by
    ``block``; unsupported inputs fail loudly instead of silently falling back.

    Args:
        A: [..., K] bfloat16 LPU activations, K divisible by ``block``.
        block: quantization block width along K (128 = the weight block).
        fp8_max: E4M3 max finite magnitude (448).
        eps: floor on the group amax so an all-zero group cannot divide by zero.
    Returns:
        (q, scale): q [..., K] uint8 E4M3 bytes; scale [..., K // block] fp32.
    """
    _require_supported(A, block, fp8_max)
    k = A.shape[-1]
    nb = k // block
    if A.numel() == 0:
        return (
            torch.empty(A.shape, dtype=torch.uint8, device=A.device),
            torch.empty(A.shape[:-1] + (nb,), dtype=torch.float32, device=A.device),
        )
    x2d = A if A.dim() == 2 else A.reshape(-1, k)
    q, s = _act_quant_op()(x2d, block, eps)
    return q.view(torch.uint8).reshape(A.shape), s.reshape(A.shape[:-1] + (nb,))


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
    unit last-dim strides, matching scale grids -- so an unsupported call is
    rejected explicitly before the op is reached.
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


class EvasFp8BlockScaledMMLinearKernel(Fp8BlockScaledMMLinearKernel):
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
        if block != [_BLOCK, _BLOCK]:
            raise NotImplementedError(
                "EVAS FP8 block linear requires 128x128 blocks, got "
                f"block={block}"
            )
        x = A if A.is_contiguous() else A.contiguous()
        q_u8, a_scale = quant_act_per_block(x, block[1], _FP8_MAX)
        if not kernel_supported(q_u8, B, a_scale, Bs, block):
            raise NotImplementedError(
                "EVAS FP8 block linear requires 128-aligned contiguous shapes "
                f"with matching scale grids; got A={tuple(A.shape)} "
                f"B={tuple(B.shape)} block={block} "
                f"a_scale={tuple(a_scale.shape)} Bs={tuple(Bs.shape)}"
            )
        return get_gems_op("w8a8_block_fp8_matmul")(
            as_fp8_operand(q_u8),
            as_fp8_operand(B),
            a_scale,
            Bs,
            block,
            output_dtype=self.config.out_dtype,
        )
