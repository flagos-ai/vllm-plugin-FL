# Copyright (c) 2026 BAAI. All rights reserved.
"""Capture-safe shared-expert sigmoid gate multiply for ``Qwen2MoeMLP`` on LPU.

At ``num_tokens == 1`` in double-die mode, ``self.expert_gate(x)[0]`` returns a
single-die ``(1, 1)`` tensor (``split_dim == -1``) while ``out`` has shape
``(1, H)`` with ``split_dim == 0``.  In ``torch_lpu``, broadcasting
``F.sigmoid(gate) * out`` across mismatched ``split_dim`` layouts triggers an
internal ``RT stream synchronize``, which fails ``LPUGraph`` capture with
``api prohibited in capture``.

Fusing ``sigmoid(gate) * out`` into a single Triton kernel keeps both ``M == 1``
and ``M > 1`` capture-safe with zero host syncs and preserves ``out``'s native
double-die layout.
"""

from __future__ import annotations

import functools
import logging

import torch

from ._patch_utils import is_patched, mark_patched, record_binding

logger = logging.getLogger(__name__)

_PATCHED = False
_SIGMOID_GATE_MUL_KERNEL = None


def _get_sigmoid_gate_mul_kernel():
    global _SIGMOID_GATE_MUL_KERNEL
    if _SIGMOID_GATE_MUL_KERNEL is not None:
        return _SIGMOID_GATE_MUL_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _sigmoid_gate_mul_kernel(
        gate_ptr,
        x_ptr,
        out_ptr,
        gate_stride_m,
        x_stride_m,
        out_stride_m,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        m = tl.program_id(0)
        tile = tl.program_id(1)
        offs = tile * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < D

        g_val = tl.load(gate_ptr + m * gate_stride_m).to(tl.float32)
        scale = (1.0 / (1.0 + tl.exp(-g_val))).to(x_ptr.dtype.element_ty).to(tl.float32)
        xv = tl.load(x_ptr + m * x_stride_m + offs, mask=mask, other=0.0).to(tl.float32)
        res = (xv * scale).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + m * out_stride_m + offs, res, mask=mask)

    _SIGMOID_GATE_MUL_KERNEL = _sigmoid_gate_mul_kernel
    return _SIGMOID_GATE_MUL_KERNEL


def _lpu_sigmoid_gate_mul(gate: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Compute ``F.sigmoid(gate) * x`` via one capture-safe Triton launch."""
    import triton

    orig_shape = x.shape
    D = orig_shape[-1]
    x_2d = x.reshape(-1, D)
    if not x_2d.is_contiguous() or x_2d.storage_offset() != 0:
        x_2d = x_2d.contiguous()
    gate_2d = gate.reshape(-1, 1)
    if not gate_2d.is_contiguous() or gate_2d.storage_offset() != 0:
        gate_2d = gate_2d.contiguous()

    M = x_2d.shape[0]
    out_2d = torch.empty_like(x_2d)
    if M == 0 or D == 0:
        return out_2d.reshape(orig_shape)

    block_d = min(1024, triton.next_power_of_2(D))
    num_tiles = triton.cdiv(D, block_d)
    kernel = _get_sigmoid_gate_mul_kernel()
    kernel[(M, num_tiles)](
        gate_2d,
        x_2d,
        out_2d,
        gate_2d.stride(0),
        x_2d.stride(0),
        out_2d.stride(0),
        D=D,
        BLOCK_D=block_d,
        num_warps=1,
        num_stages=1,
    )
    return out_2d.reshape(orig_shape)


def patch_qwen2_moe_gate() -> None:
    """Install the capture-safe shared-expert gate multiply on ``Qwen2MoeMLP``."""
    if _PATCHED:
        return
    try:
        from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP
    except ImportError:
        return

    orig = getattr(Qwen2MoeMLP, "forward", None)
    if orig is None or is_patched(orig, "_lpu_moe_gate_patched"):
        globals()["_PATCHED"] = True
        return

    @functools.wraps(orig)
    def _lpu_qwen2_moe_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.expert_gate is None or x.device.type != "lpu":
            return orig(self, x)
        gate_up, _ = self.gate_up_proj(x)
        out = self.act_fn(gate_up)
        out, _ = self.down_proj(out)
        gate = self.expert_gate(x)[0]
        if (
            gate.device.type == "lpu"
            and out.device.type == "lpu"
            and gate.shape[:-1] == out.shape[:-1]
            and gate.shape[-1] == 1
        ):
            return _lpu_sigmoid_gate_mul(gate, out)
        return torch.nn.functional.sigmoid(gate) * out

    mark_patched(_lpu_qwen2_moe_mlp_forward, "_lpu_moe_gate_patched")
    record_binding(Qwen2MoeMLP, "forward")
    Qwen2MoeMLP.forward = _lpu_qwen2_moe_mlp_forward
    globals()["_PATCHED"] = True
    logger.info("EVAS capture-safe shared-expert gate multiply installed on Qwen2MoeMLP")
