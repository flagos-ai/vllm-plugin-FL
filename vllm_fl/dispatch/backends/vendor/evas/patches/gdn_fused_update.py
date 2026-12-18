# Copyright (c) 2026 BAAI. All rights reserved.
"""GDN decode-step updates for LPU.

Routes both ``fused_recurrent_gated_delta_rule_packed_decode`` (single-token
non-spec decode fast path) and ``fused_sigmoid_gating_delta_rule_update``
(mixed-batch / varlen decode) to the public ``flaggems_vllm`` EVAS Triton
kernels on LPU with zero host synchronization, while retaining the pure-PyTorch
contract for CPU unit tests.
"""

from __future__ import annotations

import logging
import os

import torch

from ._patch_utils import rebind, record_binding

logger = logging.getLogger(__name__)

_PATCHED = False
_EVAS_GDN_UPDATE = None
_EVAS_PACKED_DECODE = None
_EVAS_OPS_PROBED = False


def _evas_gdn_ops():
    global _EVAS_GDN_UPDATE, _EVAS_PACKED_DECODE
    if os.environ.get("VLLM_FL_EVAS_TRITON_GDN_DECODE", "1").strip() == "0":
        return None, None
    if not _EVAS_OPS_PROBED:
        globals()["_EVAS_OPS_PROBED"] = True
        from ..local.gems_ops import get_gems_op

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


def _slot_state(state, slot, HV, V, K):
    """Return the writable [HV, V, K] view of one cache slot.

    The kernel addresses slots by ``stride(0)`` and only uses the first
    ``HV * V * K`` elements of each slot, so the per-slot stride may exceed
    the state itself (the warmup relies on this).
    """
    size = HV * V * K
    if state.ndim >= 3 and tuple(state.shape[1:]) == (HV, V, K):
        return state[slot]
    row = state[slot]
    if row.ndim != 1 or row.shape[0] < size or row.stride(0) != 1:
        raise ValueError(
            "GDN update: initial_state slots must be flat with unit stride"
        )
    return row[:size].view(HV, V, K)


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
    """Run one decode step per sequence and update the state in place.

    Mirrors the upstream kernel: the gate closes over the [V, K] state, the
    delta rule subtracts the state's key projection from the value, and every
    value head repeats its group's query/key head.  Sequences without a valid
    cache slot keep zero output; the kernel leaves them unwritten.
    """
    _check_supported(is_kda, initial_state, inplace_final_state, num_accepted_tokens)

    if q.device.type == "lpu":
        evas_update, _ = _evas_gdn_ops()
        if evas_update is not None:
            # The public EVAS op fuses gate computation, the delta rule, and
            # the state write in one kernel.  Passing the original cache slot
            # mapping keeps the mixed-batch extra prefill entry visible only
            # to the op's own N-sequence slice.
            out, final_state = evas_update(
                A_log=A_log,
                a=a,
                b=b,
                dt_bias=dt_bias,
                q=_dense_lpu_tensor(q),
                k=_dense_lpu_tensor(k),
                v=_dense_lpu_tensor(v),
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

    B, T, H, K = k.shape
    HV = v.shape[2]
    V = v.shape[-1]
    if HV % H:
        raise ValueError("GDN update: HV must be a multiple of H")
    N = B if cu_seqlens is None else int(cu_seqlens.numel()) - 1
    if scale is None:
        scale = float(K) ** -0.5

    group = HV // H

    out = torch.empty(v.shape, dtype=q.dtype, device=q.device)

    gates = torch.exp(A_log.float())
    bias = dt_bias.float()
    a2 = a.reshape(-1, HV).float()
    b2 = b.reshape(-1, HV).float()
    q3 = q.reshape(-1, H, K).float()
    k3 = k.reshape(-1, H, K).float()
    v3 = v.reshape(-1, HV, V).float()
    out3 = out.reshape(-1, HV, V)

    # The metadata builder emits one slot per request, ordered decode requests
    # first: a mixed batch therefore carries num_decodes + num_prefills
    # entries while this call processes only the first N sequences.
    slots_per_seq = (
        ssm_state_indices.reshape(-1)[:N].cpu().tolist()
        if ssm_state_indices is not None
        else None
    )
    bounds = cu_seqlens.cpu().tolist() if cu_seqlens is not None else None

    for seq in range(N):
        if bounds is None:
            bos, eos = seq * T, seq * T + T
        else:
            bos, eos = bounds[seq], bounds[seq + 1]
        slot = slots_per_seq[seq] if slots_per_seq is not None else seq
        if slot <= 0:
            out3[bos:eos] = 0
            continue

        h = _slot_state(initial_state, slot, HV, V, K).to(torch.float32)
        for tok in range(bos, eos):
            x = a2[tok] + bias
            bx = beta * x
            sp = torch.where(
                bx <= threshold,
                torch.log1p(torch.exp(bx)) / beta,
                x,
            )
            gain = torch.exp(-gates * sp).unsqueeze(1).unsqueeze(2)
            gate = torch.sigmoid(b2[tok]).unsqueeze(1)

            qt = q3[tok].unsqueeze(1).expand(H, group, K).reshape(HV, K)
            kt = k3[tok].unsqueeze(1).expand(H, group, K).reshape(HV, K)
            if use_qk_l2norm_in_kernel:
                qt = qt * torch.rsqrt((qt * qt).sum(1, keepdim=True) + 1e-6)
                kt = kt * torch.rsqrt((kt * kt).sum(1, keepdim=True) + 1e-6)
            qt = qt * scale

            h = h * gain
            delta = v3[tok] - (h * kt.unsqueeze(1)).sum(2)
            delta = delta * gate
            h = h + delta.unsqueeze(2) * kt.unsqueeze(1)
            out3[tok] = (h * qt.unsqueeze(1)).sum(2).to(out.dtype)

        _slot_state(initial_state, slot, HV, V, K).copy_(h.to(initial_state.dtype))

    return out, initial_state


def _dense_lpu_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous() or tensor.storage_offset() != 0:
        return tensor.clone(memory_format=torch.contiguous_format)
    if (
        tensor.device.type == "lpu"
        and tensor.numel() > 0
        and getattr(tensor, "split_dim", lambda: -1)() != -1
        and tensor.untyped_storage().size() // tensor.element_size() != tensor.numel()
    ):
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor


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
    if mixed_qkv.device.type == "lpu":
        _, evas_packed = _evas_gdn_ops()
        if evas_packed is not None:
            out_target = _dense_lpu_tensor(out)
            res_out, res_state = evas_packed(
                mixed_qkv=_dense_lpu_tensor(mixed_qkv),
                a=_dense_lpu_tensor(a),
                b=_dense_lpu_tensor(b),
                A_log=_dense_lpu_tensor(A_log),
                dt_bias=_dense_lpu_tensor(dt_bias),
                scale=scale,
                initial_state=initial_state,
                out=out_target,
                ssm_state_indices=_dense_lpu_tensor(ssm_state_indices),
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            if out_target is not out:
                out.copy_(res_out)
                return out, res_state
            return res_out, res_state
    # Fallback: unpack [q, k, v] and delegate to fused_sigmoid_gating_delta_rule_update.
    B = mixed_qkv.shape[0]
    _, HV, V, K = initial_state.shape
    qk_dim = mixed_qkv.shape[1] - HV * V
    H = qk_dim // (2 * K)
    q = mixed_qkv[:, : H * K].reshape(B, 1, H, K)
    k = mixed_qkv[:, H * K : 2 * H * K].reshape(B, 1, H, K)
    v = mixed_qkv[:, 2 * H * K :].reshape(B, 1, HV, V)
    res, _ = fused_sigmoid_gating_delta_rule_update(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        scale=scale,
        initial_state=initial_state,
        inplace_final_state=True,
        cu_seqlens=None,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=None,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    out.copy_(res)
    return out, initial_state


def patch_gdn_fused_update() -> None:
    """Swap both GDN decode entry points for EVAS Triton / LPU-safe implementations."""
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
