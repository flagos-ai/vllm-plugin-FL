# Copyright (c) 2026 BAAI. All rights reserved.
"""Make both rms_norm operands acceptable to the evas dual-die row kernel.

A row slice keeps the parent's double-die descriptor, and the row kernel takes
only ``[M, N]``, so Qwen3's ``[T, H, D]`` q/k norms flatten, call, and reshape.
"""

from __future__ import annotations

import torch

from ._patch_utils import record_binding

_PATCHED_ATTR = "_lpu_rms_norm_operands_patched"


def _flatten_for_row_kernel(x, weight):
    """Collapse leading dims when the norm is over the single trailing dim.

    Returns ``(x, None)`` when the shape is already kernel-shaped, so the
    caller can tell "reshaped" from "untouched" without a second shape test.
    """
    if (
        x.dim() > 2
        and weight is not None
        and weight.dim() == 1
        and weight.shape[0] == x.shape[-1]
    ):
        flat = x.reshape(-1, x.shape[-1])
        if flat.split_dim() == 0:
            from vllm_fl.dispatch.backends.vendor.evas.impl.attention.dual_die_view import (
                repair_view,
            )

            flat = repair_view(flat, 0)
        return flat, x.shape
    return x, None


def _needs_repair(tensor) -> bool:
    """True when the storage is wider than the logical extent it addresses.

    A view of a bigger buffer reports the parent's storage size while ``numel``
    counts only its own elements; an ordinary allocation reports exactly its
    own extent.  This is the host-only form of the staleness test: it does not
    ask the device how the descriptor splits, it only asks whether the operand
    can possibly have inherited one.  Do not add ``is_contiguous()`` here -- on
    this platform a row slice of a dual-die buffer reports non-contiguous
    (stride ``(8, 1)`` yet ``False``), i.e. the very case that needs repair is
    the one that guard would skip.
    """
    if not isinstance(tensor, torch.Tensor) or tensor.dim() == 0:
        return False
    if tensor.device.type != "lpu":
        return False
    if tensor.numel() == 0:
        return False
    return tensor.untyped_storage().size() // tensor.element_size() != tensor.numel()


def _repair(tensor):
    if tensor is None or not _needs_repair(tensor):
        return tensor
    from vllm_fl.dispatch.backends.vendor.evas.impl.attention.dual_die_view import (
        repair_view,
    )

    return repair_view(tensor, 0)


def _wrap_rms_norm(upstream):
    """Wrap the dispatch op so its operands are kernel-shaped and faithful."""

    def rms_norm(obj, x, residual=None):
        if not torch.lpu.is_double_die_enabled():
            return upstream(obj, x, residual)
        orig_shape = None
        if residual is None:
            x, orig_shape = _flatten_for_row_kernel(x, getattr(obj, "weight", None))
        out = upstream(obj, _repair(x), _repair(residual))
        if orig_shape is None:
            return out
        return out.reshape(orig_shape)

    return rms_norm


_GEMMA_RMS_NORM_KERNEL = None
_RMSNORM_GATED_KERNEL = None


def _is_lpu_double_die() -> bool:
    lpu = getattr(torch, "lpu", None)
    fn = getattr(lpu, "is_double_die_enabled", None)
    return bool(callable(fn) and fn())


def _alloc_matching_lpu(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if _is_lpu_double_die():
        sd = None if shape[0] <= 1 else 0
        return torch.ops.lpu.empty_with_format(
            list(shape),
            dtype=dtype,
            device=device,
            split_dim=sd,
            die_affinity=0,
        )
    return torch.empty(shape, dtype=dtype, device=device)


def _get_gemma_rms_norm_kernel():
    global _GEMMA_RMS_NORM_KERNEL
    if _GEMMA_RMS_NORM_KERNEL is not None:
        return _GEMMA_RMS_NORM_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _gemma_rms_norm_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        out_ptr,
        res_out_ptr,
        x_stride_m,
        x_stride_h,
        res_stride_m,
        res_stride_h,
        out_stride_m,
        out_stride_h,
        eps,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
    ):
        m = tl.program_id(0)
        h = tl.program_id(1)
        x_row = m * x_stride_m + h * x_stride_h
        out_row = m * out_stride_m + h * out_stride_h
        if SINGLE_PASS:
            offs = tl.arange(0, BLOCK_N)
            mask = offs < D
            xv = tl.load(x_ptr + x_row + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_RESIDUAL:
                res_row = m * res_stride_m + h * res_stride_h
                rv = tl.load(res_ptr + res_row + offs, mask=mask, other=0.0).to(
                    tl.float32
                )
                val = xv + rv
                tl.store(
                    res_out_ptr + out_row + offs,
                    val.to(res_out_ptr.dtype.element_ty),
                    mask=mask,
                )
            else:
                val = xv
            var = tl.sum(val * val, axis=0) / D
            inv_rms = tl.rsqrt(var + eps)
            wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32) + 1.0
            out_v = (val * inv_rms * wv).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + out_row + offs, out_v, mask=mask)
        else:
            sum_sq = 0.0
            for start in range(0, D, BLOCK_N):
                offs = start + tl.arange(0, BLOCK_N)
                mask = offs < D
                xv = tl.load(x_ptr + x_row + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_RESIDUAL:
                    res_row = m * res_stride_m + h * res_stride_h
                    rv = tl.load(res_ptr + res_row + offs, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    val = xv + rv
                    tl.store(
                        res_out_ptr + out_row + offs,
                        val.to(res_out_ptr.dtype.element_ty),
                        mask=mask,
                    )
                else:
                    val = xv
                sum_sq += tl.sum(val * val, axis=0)
            inv_rms = tl.rsqrt(sum_sq / D + eps)
            for start in range(0, D, BLOCK_N):
                offs = start + tl.arange(0, BLOCK_N)
                mask = offs < D
                xv = tl.load(x_ptr + x_row + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_RESIDUAL:
                    res_row = m * res_stride_m + h * res_stride_h
                    rv = tl.load(res_ptr + res_row + offs, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    val = xv + rv
                else:
                    val = xv
                wv = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32) + 1.0
                out_v = (val * inv_rms * wv).to(out_ptr.dtype.element_ty)
                tl.store(out_ptr + out_row + offs, out_v, mask=mask)

    _GEMMA_RMS_NORM_KERNEL = _gemma_rms_norm_kernel
    return _GEMMA_RMS_NORM_KERNEL


def _ensure_dense_zero_offset(t: torch.Tensor) -> torch.Tensor:
    """Return a dense zero-offset tensor safe for FlagTree EVAS Triton launches."""
    if t.is_contiguous() and t.storage_offset() == 0:
        return t
    if t.is_contiguous():
        dst = _alloc_matching_lpu(tuple(t.shape), t.dtype, t.device)
        dst.copy_(t)
        return dst
    return t.contiguous()


def _lpu_gemma_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
):
    import triton

    if _is_lpu_double_die():
        x = _repair(x)
        if residual is not None:
            residual = _repair(residual)
    x = _ensure_dense_zero_offset(x)
    if residual is not None:
        residual = _ensure_dense_zero_offset(residual)

    orig_shape = x.shape
    D = orig_shape[-1]
    if x.ndim == 2:
        M, H = orig_shape[0], 1
        x_sm, x_sh = x.stride(0), 0
    elif x.ndim == 3:
        M, H = orig_shape[0], orig_shape[1]
        x_sm, x_sh = x.stride(0), x.stride(1)
    else:
        return None

    if residual is not None:
        if residual.shape != orig_shape or residual.stride(-1) != 1:
            return None
        r_sm = residual.stride(0)
        r_sh = residual.stride(1) if residual.ndim == 3 else 0
    else:
        r_sm, r_sh = 0, 0

    out = _alloc_matching_lpu(orig_shape, x.dtype, x.device)
    res_out = (
        _alloc_matching_lpu(orig_shape, x.dtype, x.device)
        if residual is not None
        else out
    )
    if x.numel() == 0:
        return (out, res_out) if residual is not None else out

    out_sm = out.stride(0)
    out_sh = out.stride(1) if out.ndim == 3 else 0
    block_n = min(1024, triton.next_power_of_2(D))
    single_pass = block_n >= D
    kernel = _get_gemma_rms_norm_kernel()
    kernel[(M, H)](
        x,
        residual if residual is not None else x,
        weight,
        out,
        res_out,
        x_sm,
        x_sh,
        r_sm,
        r_sh,
        out_sm,
        out_sh,
        float(eps),
        D=D,
        BLOCK_N=block_n,
        HAS_RESIDUAL=residual is not None,
        SINGLE_PASS=single_pass,
        num_warps=1,
        num_stages=1,
    )
    if residual is not None:
        return out, res_out
    return out


def _get_rmsnorm_gated_kernel():
    global _RMSNORM_GATED_KERNEL
    if _RMSNORM_GATED_KERNEL is not None:
        return _RMSNORM_GATED_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _rmsnorm_gated_kernel(
        x_ptr,
        z_ptr,
        w_ptr,
        out_ptr,
        x_stride_m,
        x_stride_h,
        z_stride_m,
        z_stride_h,
        out_stride_m,
        out_stride_h,
        eps,
        G_DIM: tl.constexpr,
        GROUPS_PER_W: tl.constexpr,
        BLOCK_G: tl.constexpr,
        HAS_Z: tl.constexpr,
        NORM_BEFORE_GATE: tl.constexpr,
        USE_SIGMOID: tl.constexpr,
    ):
        m = tl.program_id(0)
        g_idx = tl.program_id(1)
        offs = tl.arange(0, BLOCK_G)
        mask = offs < G_DIM

        x_base = m * x_stride_m + g_idx * x_stride_h
        xv = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)

        if HAS_Z:
            z_base = m * z_stride_m + g_idx * z_stride_h
            zv = tl.load(z_ptr + z_base + offs, mask=mask, other=0.0).to(tl.float32)
            sig_z = 1.0 / (1.0 + tl.exp(-zv))
            gate = sig_z if USE_SIGMOID else (zv * sig_z)
            if not NORM_BEFORE_GATE:
                xv = xv * gate

        var = tl.sum(xv * xv, axis=0) / G_DIM
        inv_rms = tl.rsqrt(var + eps)
        w_group = g_idx % GROUPS_PER_W
        wv = tl.load(w_ptr + w_group * G_DIM + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        out_v = xv * inv_rms * wv

        if HAS_Z and NORM_BEFORE_GATE:
            out_v = out_v * gate

        out_base = m * out_stride_m + g_idx * out_stride_h
        tl.store(
            out_ptr + out_base + offs, out_v.to(out_ptr.dtype.element_ty), mask=mask
        )

    _RMSNORM_GATED_KERNEL = _rmsnorm_gated_kernel
    return _RMSNORM_GATED_KERNEL


def _lpu_rmsnorm_gated(
    x: torch.Tensor,
    z: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    group_size: int | None,
    norm_before_gate: bool,
    activation: str,
):
    import triton

    if x.device.type != "lpu" or x.stride(-1) != 1 or x.ndim not in (2, 3):
        return None
    if activation not in ("silu", "swish", "sigmoid"):
        return None
    hidden = x.shape[-1]
    g_dim = hidden if group_size is None else group_size
    if g_dim <= 0 or hidden % g_dim != 0 or g_dim > 1024:
        return None
    groups_per_w = hidden // g_dim
    if weight.shape != (hidden,) or not weight.is_contiguous():
        return None

    if _is_lpu_double_die():
        x = _repair(x)
    x = _ensure_dense_zero_offset(x)

    M = x.shape[0]
    if x.ndim == 2:
        total_groups = groups_per_w
        x_sm, x_sh = x.stride(0), g_dim
    else:
        if groups_per_w != 1:
            return None
        total_groups = x.shape[1]
        x_sm, x_sh = x.stride(0), x.stride(1)

    if z is not None:
        if z.shape != x.shape or z.stride(-1) != 1:
            return None
        z_in = _ensure_dense_zero_offset(z)
        if _is_lpu_double_die():
            z_in = _repair(z_in)
        if x.ndim == 2:
            z_sm, z_sh = z_in.stride(0), g_dim
        else:
            z_sm, z_sh = z_in.stride(0), z_in.stride(1)
    else:
        z_in = x
        z_sm, z_sh = 0, 0

    out = _alloc_matching_lpu(tuple(x.shape), x.dtype, x.device)
    if x.numel() == 0:
        return out

    out_sm = out.stride(0)
    out_sh = g_dim if out.ndim == 2 else out.stride(1)
    block_g = triton.next_power_of_2(g_dim)
    kernel = _get_rmsnorm_gated_kernel()
    kernel[(M, total_groups)](
        x,
        z_in,
        weight,
        out,
        x_sm,
        x_sh,
        z_sm,
        z_sh,
        out_sm,
        out_sh,
        float(eps),
        G_DIM=g_dim,
        GROUPS_PER_W=groups_per_w,
        BLOCK_G=block_g,
        HAS_Z=z is not None,
        NORM_BEFORE_GATE=bool(norm_before_gate),
        USE_SIGMOID=(activation == "sigmoid"),
        num_warps=1,
        num_stages=1,
    )
    return out


def _patch_gemma_and_gated_rms_norm() -> None:
    try:
        from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNormGated
    except ImportError:
        return

    orig_gemma = getattr(GemmaRMSNorm, "forward_native", None)
    if orig_gemma is not None and not getattr(orig_gemma, "_lpu_triton_patched", False):

        def _lpu_gemma_forward_native(self, x: torch.Tensor, residual=None):
            if (
                x.device.type == "lpu"
                and x.stride(-1) == 1
                and self.weight.device == x.device
                and self.weight.is_contiguous()
            ):
                res = _lpu_gemma_rms_norm(
                    x, self.weight, self.variance_epsilon, residual
                )
                if res is not None:
                    return res
            return orig_gemma(self, x, residual)

        _lpu_gemma_forward_native._lpu_triton_patched = True
        record_binding(GemmaRMSNorm, "forward_native")
        GemmaRMSNorm.forward_native = _lpu_gemma_forward_native

    orig_gated = getattr(RMSNormGated, "forward_native", None)
    if orig_gated is not None and not getattr(orig_gated, "_lpu_triton_patched", False):

        def _lpu_gated_forward_native(self, x: torch.Tensor, z=None):
            if x.device.type == "lpu" and self.weight.device == x.device:
                res = _lpu_rmsnorm_gated(
                    x,
                    z,
                    self.weight,
                    self.eps,
                    self.group_size,
                    self.norm_before_gate,
                    self.activation,
                )
                if res is not None:
                    return res
            return orig_gated(self, x, z)

        _lpu_gated_forward_native._lpu_triton_patched = True
        record_binding(RMSNormGated, "forward_native")
        RMSNormGated.forward_native = _lpu_gated_forward_native


def patch_rms_norm_operands() -> None:
    """Wrap ``vllm_fl.ops.layernorm._rms_norm`` and fuse Gemma/Gated norms on LPU."""
    import vllm_fl.ops.layernorm as layernorm

    if not getattr(layernorm, _PATCHED_ATTR, False):
        record_binding(layernorm, "_rms_norm")
        layernorm._rms_norm = _wrap_rms_norm(layernorm._rms_norm)
        record_binding(layernorm, _PATCHED_ATTR)
        setattr(layernorm, _PATCHED_ATTR, True)
    _patch_gemma_and_gated_rms_norm()
