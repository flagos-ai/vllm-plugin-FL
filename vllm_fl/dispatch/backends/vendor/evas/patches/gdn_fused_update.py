# Copyright (c) 2026 BAAI. All rights reserved.
"""GDN decode-step updates for LPU.

Routes both ``fused_recurrent_gated_delta_rule_packed_decode`` (single-token
non-spec decode fast path) and ``fused_sigmoid_gating_delta_rule_update``
(mixed-batch / varlen decode) to ``flaggems_vllm``'s capture-safe EVAS Triton
kernels on LPU with zero host synchronization, while retaining the pure-PyTorch
contract for CPU unit tests.
"""

from __future__ import annotations

import inspect
import logging
import os

import torch

from ..local.gems_ops import get_gems_op
from ._patch_utils import rebind, record_binding

logger = logging.getLogger(__name__)

_PATCHED = False
_EVAS_RECURRENT_FWD = None
_EVAS_PACKED_DECODE = None
_EVAS_OPS_PROBED = False
_GDN_GATING_KERNEL = None


# Keep the callable alongside its identity to cache even unhashable callables.
_UNIQUE_SLOTS_SUPPORT = {}


def _supports_assume_unique_slots(evas_fwd):
    # Cache signature inspection off the repeated decode path.
    key = id(evas_fwd)
    if key not in _UNIQUE_SLOTS_SUPPORT:
        try:
            params = inspect.signature(evas_fwd).parameters.values()
        except (TypeError, ValueError):
            # Opaque callables get the baseline arguments only.
            supported = False
        else:
            supported = any(
                param.kind == inspect.Parameter.VAR_KEYWORD
                or (
                    param.name == "assume_unique_slots"
                    and param.kind
                    in (
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.KEYWORD_ONLY,
                    )
                )
                for param in params
            )
        _UNIQUE_SLOTS_SUPPORT[key] = (evas_fwd, supported)
    return _UNIQUE_SLOTS_SUPPORT[key][1]


def _evas_gdn_decode_ops():
    global _EVAS_RECURRENT_FWD, _EVAS_PACKED_DECODE, _EVAS_OPS_PROBED
    if os.environ.get("VLLM_FL_EVAS_TRITON_GDN_DECODE", "1").strip() == "0":
        return None, None
    if not _EVAS_OPS_PROBED:
        _EVAS_OPS_PROBED = True
        _EVAS_RECURRENT_FWD = get_gems_op(
            "fused_recurrent_gated_delta_rule_fwd", required=False
        )
        try:
            from flaggems_vllm.ops.FLA import (
                fused_recurrent_gated_delta_rule_packed_decode as _packed,
            )

            _EVAS_PACKED_DECODE = _packed
        except ImportError as exc:
            _EVAS_PACKED_DECODE = None
            logger.warning(
                "EVAS GDN packed decode public op unavailable (%s: %s); "
                "keeping the pure-PyTorch fallback",
                type(exc).__name__,
                exc,
            )
    return _EVAS_RECURRENT_FWD, _EVAS_PACKED_DECODE


def _get_gdn_gating_kernel():
    global _GDN_GATING_KERNEL
    if _GDN_GATING_KERNEL is not None:
        return _GDN_GATING_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _gdn_gating_kernel(
        a_ptr,
        b_ptr,
        dt_bias_ptr,
        a_log_ptr,
        g_ptr,
        beta_ptr,
        a_stride_m,
        b_stride_m,
        beta_sp,
        threshold,
        HV: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        m = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < HV
        av = tl.load(a_ptr + m * a_stride_m + offs, mask=mask, other=0.0).to(tl.float32)
        bv = tl.load(b_ptr + m * b_stride_m + offs, mask=mask, other=0.0).to(tl.float32)
        dtv = tl.load(dt_bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        alog = tl.load(a_log_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = av + dtv
        bx = beta_sp * x
        safe_bx = tl.where(bx > threshold, 0.0, bx)
        sp = tl.where(bx > threshold, x, tl.log(1.0 + tl.exp(safe_bx)) / beta_sp)
        g_val = -tl.exp(alog) * sp
        beta_val = 1.0 / (1.0 + tl.exp(-bv))
        tl.store(g_ptr + m * HV + offs, g_val, mask=mask)
        tl.store(beta_ptr + m * HV + offs, beta_val, mask=mask)

    _GDN_GATING_KERNEL = _gdn_gating_kernel
    return _GDN_GATING_KERNEL


def _compute_gdn_gating_lpu(
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    A_log: torch.Tensor,
    q_shape: tuple[int, ...],
    hv: int,
    beta_sp: float = 1.0,
    threshold: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 ``(g, beta_t)`` for decode recurrence in one Triton launch."""
    import triton

    a2 = a.reshape(-1, hv)
    b2 = b.reshape(-1, hv)
    if not a2.is_contiguous() or a2.storage_offset() != 0:
        a2 = a2.contiguous()
    if not b2.is_contiguous() or b2.storage_offset() != 0:
        b2 = b2.contiguous()
    dt_flat = dt_bias.reshape(-1)
    if not dt_flat.is_contiguous() or dt_flat.storage_offset() != 0:
        dt_flat = dt_flat.contiguous()
    alog_flat = A_log.reshape(-1)
    if not alog_flat.is_contiguous() or alog_flat.storage_offset() != 0:
        alog_flat = alog_flat.contiguous()

    M = a2.shape[0]
    lpu = getattr(torch, "lpu", None)
    dual = bool(
        lpu is not None
        and callable(getattr(lpu, "is_double_die_enabled", None))
        and lpu.is_double_die_enabled()
    )
    if dual:
        # Keep tiny (M, HV) gating buffers single-die so reshaping to
        # (q_shape[0], q_shape[1], HV) with q_shape[0] == 1 never carries a
        # stale split_dim=0 descriptor across mixed prefill+decode batches.
        g_2d = torch.ops.lpu.empty_with_format(
            (M, hv),
            dtype=torch.float32,
            device=a.device,
            split_dim=None,
            die_affinity=0,
        )
        beta_2d = torch.ops.lpu.empty_with_format(
            (M, hv),
            dtype=torch.float32,
            device=a.device,
            split_dim=None,
            die_affinity=0,
        )
    else:
        g_2d = torch.empty((M, hv), dtype=torch.float32, device=a.device)
        beta_2d = torch.empty((M, hv), dtype=torch.float32, device=a.device)
    if M > 0:
        kernel = _get_gdn_gating_kernel()
        block_h = triton.next_power_of_2(max(hv, 16))
        kernel[(M,)](
            a2,
            b2,
            dt_flat,
            alog_flat,
            g_2d,
            beta_2d,
            a2.stride(0),
            b2.stride(0),
            float(beta_sp),
            float(threshold),
            HV=hv,
            BLOCK_H=block_h,
            num_warps=1,
            num_stages=1,
        )
    return g_2d.reshape(q_shape[0], q_shape[1], hv), beta_2d.reshape(
        q_shape[0], q_shape[1], hv
    )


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

    B, T, H, K = k.shape
    HV = v.shape[2]
    V = v.shape[-1]
    if HV % H:
        raise ValueError("GDN update: HV must be a multiple of H")
    N = B if cu_seqlens is None else int(cu_seqlens.numel()) - 1
    if scale is None:
        scale = float(K) ** -0.5

    if (
        q.device.type == "lpu"
        and initial_state.ndim == 4
        and tuple(initial_state.shape[1:]) == (HV, V, K)
    ):
        evas_fwd, _ = _evas_gdn_decode_ops()
        if evas_fwd is not None:
            g_t, beta_t = _compute_gdn_gating_lpu(
                a, b, dt_bias, A_log, q.shape, HV, beta_sp=beta, threshold=threshold
            )
            cu_in = None if cu_seqlens is None else _dense_lpu_tensor(cu_seqlens)
            idx_in = None
            if ssm_state_indices is not None:
                idx_in = _dense_lpu_tensor(ssm_state_indices.reshape(-1)[:N])
            q_in = _dense_lpu_tensor(q)
            k_in = _dense_lpu_tensor(k)
            v_in = _dense_lpu_tensor(v)
            # A TypeError can occur after an in-place write, so call only once.
            kwargs = {}
            if _supports_assume_unique_slots(evas_fwd):
                kwargs["assume_unique_slots"] = True
            out, _ = evas_fwd(
                q_in,
                k_in,
                v_in,
                g_t,
                beta_t,
                float(scale),
                initial_state,
                inplace_final_state=True,
                cu_seqlens=cu_in,
                ssm_state_indices=idx_in,
                num_accepted_tokens=None,
                use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
                **kwargs,
            )
            return out, initial_state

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
        _, evas_packed = _evas_gdn_decode_ops()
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
    global _PATCHED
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
    _PATCHED = True
