# Copyright (c) 2026 BAAI. All rights reserved.
"""Capture-safe QKV+gate split for ``Qwen3NextAttention`` on LPU.

At ``num_tokens == 1`` (single-die), ``Qwen3NextAttention._project_qkv_gate``
runs ``q, gate = torch.chunk(q_gate.view(1, H, 2 * D), 2, dim=-1)`` followed by
``q.reshape(1, -1)``.  In ``torch_lpu``, materializing that non-contiguous
single-die view triggers an internal ``RT stream synchronize``, which raises
``evError_t=2175`` / ``api prohibited in capture`` during ``LPUGraph`` capture.

Extracting ``(q, gate, k, v)`` in a single Triton kernel produces dense,
zero-offset outputs for both ``M == 1`` and ``M > 1``, keeping decode capture
sync-free and avoiding intermediate strided copies.
"""

from __future__ import annotations

import functools
import logging

import torch

from ._patch_utils import record_binding

logger = logging.getLogger(__name__)

_PATCHED = False
_SPLIT_QKV_GATE_KERNEL = None


def _get_split_qkv_gate_kernel():
    global _SPLIT_QKV_GATE_KERNEL
    if _SPLIT_QKV_GATE_KERNEL is not None:
        return _SPLIT_QKV_GATE_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _split_qkv_gate_kernel(
        qkv_ptr,
        q_ptr,
        gate_ptr,
        k_ptr,
        v_ptr,
        stride_m,
        num_heads,
        num_kv_heads,
        head_dim,
        BLOCK_D: tl.constexpr,
    ):
        m = tl.program_id(0)
        h = tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < head_dim

        row_base = m * stride_m
        qg_base = row_base + h * (2 * head_dim)
        q_vals = tl.load(qkv_ptr + qg_base + offs, mask=mask, other=0.0)
        g_vals = tl.load(qkv_ptr + qg_base + head_dim + offs, mask=mask, other=0.0)
        q_dst = (m * num_heads + h) * head_dim + offs
        tl.store(q_ptr + q_dst, q_vals, mask=mask)
        tl.store(gate_ptr + q_dst, g_vals, mask=mask)

        if h < num_kv_heads:
            k_base = row_base + (2 * num_heads + h) * head_dim
            v_base = row_base + (2 * num_heads + num_kv_heads + h) * head_dim
            k_vals = tl.load(qkv_ptr + k_base + offs, mask=mask, other=0.0)
            v_vals = tl.load(qkv_ptr + v_base + offs, mask=mask, other=0.0)
            kv_dst = (m * num_kv_heads + h) * head_dim + offs
            tl.store(k_ptr + kv_dst, k_vals, mask=mask)
            tl.store(v_ptr + kv_dst, v_vals, mask=mask)

    _SPLIT_QKV_GATE_KERNEL = _split_qkv_gate_kernel
    return _SPLIT_QKV_GATE_KERNEL


def _lpu_split_qkv_gate(
    qkv: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    import triton

    orig_shape = qkv.shape[:-1]
    qkv_2d = qkv.reshape(-1, qkv.shape[-1])
    num_tokens = qkv_2d.shape[0]
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim

    lpu_mod = getattr(torch, "lpu", None)
    dual = bool(
        lpu_mod is not None
        and callable(getattr(lpu_mod, "is_double_die_enabled", None))
        and lpu_mod.is_double_die_enabled()
    )
    if dual:
        sd = 0 if (num_tokens >= 2 and num_tokens % 2 == 0) else None
        alloc = lambda cols: torch.ops.lpu.empty_with_format(
            (num_tokens, cols),
            dtype=qkv.dtype,
            device=qkv.device,
            split_dim=sd,
            die_affinity=0,
        )
    else:
        alloc = lambda cols: torch.empty(
            (num_tokens, cols), dtype=qkv.dtype, device=qkv.device
        )

    q_out = alloc(q_size)
    gate_out = alloc(q_size)
    k_out = alloc(kv_size)
    v_out = alloc(kv_size)

    kernel = _get_split_qkv_gate_kernel()
    block_d = triton.next_power_of_2(head_dim)
    kernel[(num_tokens, num_heads)](
        qkv_2d,
        q_out,
        gate_out,
        k_out,
        v_out,
        qkv_2d.stride(0),
        num_heads,
        num_kv_heads,
        head_dim,
        BLOCK_D=block_d,
        num_warps=1,
        num_stages=1,
    )
    if len(orig_shape) != 1:
        q_out = q_out.view(*orig_shape, q_size)
        gate_out = gate_out.view(*orig_shape, q_size)
        k_out = k_out.view(*orig_shape, kv_size)
        v_out = v_out.view(*orig_shape, kv_size)
    return q_out, gate_out, k_out, v_out


def patch_qwen3_next_qkv_gate() -> None:
    """Install the capture-safe QKV+gate Triton split on ``Qwen3NextAttention``."""
    global _PATCHED
    if _PATCHED:
        return
    try:
        from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
    except ImportError:
        return

    orig = getattr(Qwen3NextAttention, "_project_qkv_gate", None)
    if orig is None or getattr(orig, "_lpu_qkv_gate_patched", False):
        _PATCHED = True
        return

    @functools.wraps(orig)
    def _lpu_project_qkv_gate(self, qkv: torch.Tensor, positions: torch.Tensor):
        if (
            self.attn_output_gate
            and not self.use_fused_qk_norm_rope_gate
            and qkv.device.type == "lpu"
            and qkv.is_contiguous()
            and qkv.storage_offset() == 0
            and qkv.numel() > 0
            and self.num_heads >= self.num_kv_heads
            and self.q_size == self.num_heads * self.head_dim
            and self.kv_size == self.num_kv_heads * self.head_dim
            and qkv.shape[-1] == 2 * self.q_size + 2 * self.kv_size
        ):
            q, gate, k, v = _lpu_split_qkv_gate(
                qkv, self.num_heads, self.num_kv_heads, self.head_dim
            )
            q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).view(
                -1, self.num_heads * self.head_dim
            )
            k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).view(
                -1, self.num_kv_heads * self.head_dim
            )
            q, k = self.rotary_emb(positions, q, k)
            return q, k, v, gate
        return orig(self, qkv, positions)

    _lpu_project_qkv_gate._lpu_qkv_gate_patched = True
    record_binding(Qwen3NextAttention, "_project_qkv_gate")
    Qwen3NextAttention._project_qkv_gate = _lpu_project_qkv_gate
    _PATCHED = True
    logger.info(
        "EVAS capture-safe QKV+gate split installed on Qwen3NextAttention"
    )
