# Copyright (c) 2026 BAAI. All rights reserved.
"""GDN decode-step updates for LPU.

Routes both ``fused_recurrent_gated_delta_rule_packed_decode`` (single-token
non-spec decode fast path) and ``fused_sigmoid_gating_delta_rule_update``
(mixed-batch / varlen decode) to the public ``flaggems_vllm`` EVAS Triton
kernels on LPU with zero host synchronization.  The public provider is
required on LPU; unsupported modes and missing providers fail fast instead of
running a second pure-PyTorch copy of the recurrence.
"""

from __future__ import annotations

import torch

from ..local.gems_ops import get_gems_op
from ..local.lpu_tensors import dense_lpu_tensor
from ._patch_utils import rebind, record_binding


_PATCHED = False
_EVAS_GDN_UPDATE = None
_EVAS_PACKED_DECODE = None
_EVAS_OPS_PROBED = False


def _evas_gdn_ops():
    global _EVAS_GDN_UPDATE, _EVAS_PACKED_DECODE
    if not _EVAS_OPS_PROBED:
        globals()["_EVAS_OPS_PROBED"] = True
        _EVAS_GDN_UPDATE = get_gems_op(
            "fused_sigmoid_gating_delta_rule_update", required=False
        )
        _EVAS_PACKED_DECODE = get_gems_op(
            "fused_recurrent_gated_delta_rule_packed_decode", required=False
        )
    return _EVAS_GDN_UPDATE, _EVAS_PACKED_DECODE


def _check_supported(is_kda, initial_state, inplace_final_state, num_accepted_tokens):
    if is_kda:
        raise NotImplementedError("GDN update: the KDA gating layout is unsupported")
    if num_accepted_tokens is not None:
        raise NotImplementedError("GDN update: speculative decoding is unsupported")
    if initial_state is None:
        raise NotImplementedError("GDN update: initial_state is required")
    if not inplace_final_state:
        raise NotImplementedError(
            "GDN update: only the in-place final-state contract is implemented"
        )


def fused_sigmoid_gating_delta_rule_update(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    is_kda: bool = False,
):
    """Route one LPU decode step per sequence through the public EVAS kernel.

    The public EVAS op fuses gate computation, the delta rule, and the state
    write in one kernel; it addresses slots by ``ssm_state_indices`` and keeps
    the mixed-batch extra prefill entry visible only to its own N-sequence
    slice.  Non-LPU tensors and a missing provider raise instead of falling
    back to a second Python implementation.
    """
    _check_supported(is_kda, initial_state, inplace_final_state, num_accepted_tokens)
    if q.device.type != "lpu":
        raise RuntimeError("EVAS GDN update requires LPU tensors")
    evas_update, _ = _evas_gdn_ops()
    if evas_update is None:
        raise RuntimeError(
            "EVAS GDN update requires "
            "flaggems_vllm.fused_sigmoid_gating_delta_rule_update"
        )
    out, final_state = evas_update(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=dense_lpu_tensor(q),
        k=dense_lpu_tensor(k),
        v=dense_lpu_tensor(v),
        beta=beta,
        threshold=threshold,
        scale=scale,
        initial_state=initial_state,
        inplace_final_state=True,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=None,
        use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
        is_kda=False,
    )
    return out, final_state


def fused_recurrent_gated_delta_rule_packed_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = False,
):
    """Route vLLM's packed single-token GDN decode to the EVAS Triton kernel."""
    if mixed_qkv.device.type != "lpu":
        raise RuntimeError("EVAS packed GDN decode requires LPU tensors")
    _, evas_packed = _evas_gdn_ops()
    if evas_packed is None:
        raise RuntimeError(
            "EVAS packed GDN decode requires "
            "flaggems_vllm.fused_recurrent_gated_delta_rule_packed_decode"
        )
    out_target = dense_lpu_tensor(out)
    res_out, res_state = evas_packed(
        mixed_qkv=dense_lpu_tensor(mixed_qkv),
        a=dense_lpu_tensor(a),
        b=dense_lpu_tensor(b),
        A_log=dense_lpu_tensor(A_log),
        dt_bias=dense_lpu_tensor(dt_bias),
        scale=scale,
        initial_state=initial_state,
        out=out_target,
        ssm_state_indices=dense_lpu_tensor(ssm_state_indices),
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    if out_target is not out:
        out.copy_(res_out)
        return out, res_state
    return res_out, res_state


def patch_gdn_fused_update() -> None:
    """Swap both GDN decode entry points for the public EVAS providers."""
    if _PATCHED:
        return
    from vllm.third_party.flash_linear_attention.ops import (
        fused_recurrent,
        fused_sigmoid_gating,
    )

    replacements = {
        "fused_sigmoid_gating_delta_rule_update": (
            fused_sigmoid_gating.fused_sigmoid_gating_delta_rule_update,
            fused_sigmoid_gating_delta_rule_update,
        ),
    }
    record_binding(fused_sigmoid_gating, "fused_sigmoid_gating_delta_rule_update")
    fused_sigmoid_gating.fused_sigmoid_gating_delta_rule_update = (
        fused_sigmoid_gating_delta_rule_update
    )
    orig_packed = getattr(
        fused_recurrent, "fused_recurrent_gated_delta_rule_packed_decode", None
    )
    if orig_packed is not None:
        replacements["fused_recurrent_gated_delta_rule_packed_decode"] = (
            orig_packed,
            fused_recurrent_gated_delta_rule_packed_decode,
        )
        record_binding(
            fused_recurrent, "fused_recurrent_gated_delta_rule_packed_decode"
        )
        fused_recurrent.fused_recurrent_gated_delta_rule_packed_decode = (
            fused_recurrent_gated_delta_rule_packed_decode
        )
    rebind(replacements)
    globals()["_PATCHED"] = True
