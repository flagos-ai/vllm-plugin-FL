# Copyright (c) 2026 BAAI. All rights reserved.
"""Route LPU GEMM to FlagGems Triton kernels because native 2-D GEMM is wrong.

2-D products use ``mm``/``mm_out``. Batched 3-D products use ``bmm`` above a
size gate (small ones use ``einsum``) and ``bmm_out`` when ``out`` is passed.
"""

import torch
import torch.nn.functional as _F

from ._patch_utils import bind_attribute

_PATCHED = False
_ORIG_LINEAR = None
_ORIG_MATMUL = None
_ORIG_MM = None
_ORIG_BMM = None

# --- flag_gems.mm as the 2D GEMM source of truth (lazy, fail-safe) -----------
# Lazy on first call so ENABLE_DOUBLE_DIE is final.  None=untried,
# False=import/API failure, else the callable.  A call-time exception
# propagates and does not latch.
_FG_MM = None
_FG_MM_OUT = None


def _on_lpu(*tensors: torch.Tensor) -> bool:
    """Keep non-LPU callers (CPU tests, host refs, offload) on original paths."""
    return all(t.device.type == "lpu" for t in tensors)


def _fg_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """[M,K] @ [K,N] via flag_gems.mm when available, else local einsum."""
    global _FG_MM
    if not _on_lpu(a, b):
        return torch.einsum("mk,kn->mn", a, b)
    if _FG_MM is None:
        try:
            from flag_gems import mm as _fg  # evas override = Triton GEMM
            _FG_MM = _fg
        except Exception as exc:  # noqa: BLE001 — fail-safe, never breaks infer
            print(f"[gemm] flag_gems.mm import failed, using einsum fallback: "
                  f"{exc}", flush=True)
            _FG_MM = False
    if _FG_MM is False:
        return torch.einsum("mk,kn->mn", a, b)
    return _FG_MM(a, b)


def _check_out_device(ref: torch.Tensor, out: torch.Tensor) -> None:
    """Reject a device-mismatched out before any kernel launch or resize."""
    if out.device != ref.device:
        raise RuntimeError(
            f"Expected out tensor to be on device {ref.device}, "
            f"but got {out.device}"
        )


def _commit_out(out: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
    """Commit a staged result honoring the FlagGems out= resize contract."""
    if tuple(out.shape) != tuple(res.shape):
        out.resize_(res.shape)
    if res.numel() > 0:
        out.copy_(res)
    return out


def _fg_mm_out(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """[M,K] @ [K,N] into ``out`` via flag_gems.mm_out (unified out contract)."""
    global _FG_MM_OUT
    if not _on_lpu(a, b):
        return _commit_out(out, torch.einsum("mk,kn->mn", a, b))
    if _FG_MM_OUT is None:
        try:
            from flag_gems import mm_out as _fg  # evas override = Triton GEMM
            _FG_MM_OUT = _fg
        except Exception as exc:  # noqa: BLE001 — fail-safe, never breaks infer
            print(f"[gemm] flag_gems.mm_out import failed, using staged "
                  f"fallback: {exc}", flush=True)
            _FG_MM_OUT = False
    if _FG_MM_OUT is False:
        return _commit_out(out, _fg_mm(a, b))
    return _FG_MM_OUT(a, b, out=out)


# --- flag_gems.bmm for 3D x 3D (lazy, same fail-safe shape as _fg_mm) --------
# The evas bmm kernel costs the same per launch while einsum pays per batch,
# so large batches or large tiles take the kernel and small ones keep einsum.
_FG_BMM = None  # None=untried, False=unavailable/failed, else the callable
_FG_BMM_OUT = None
_BMM_TRITON_MIN_MACS = 1 << 24  # b < min batch: below this einsum was faster
_BMM_TRITON_MIN_BATCH = 32  # per-batch einsum cost dominates from here


def _use_triton_bmm(b: int, m: int, k: int, n: int) -> bool:
    """Whether a [b, m, k] @ [b, k, n] bmm should take the Triton kernel."""
    return b >= _BMM_TRITON_MIN_BATCH or b * m * k * n >= _BMM_TRITON_MIN_MACS


def _fg_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """[B,M,K] @ [B,K,N] via flag_gems.bmm when available, else local einsum."""
    global _FG_BMM
    if not _on_lpu(a, b):
        return torch.einsum("bik,bkj->bij", a, b)
    if _FG_BMM is None:
        try:
            from flag_gems import bmm as _fg  # evas override = Triton batched GEMM
            _FG_BMM = _fg
        except Exception as exc:  # noqa: BLE001 — fail-safe, never breaks infer
            print(f"[gemm] flag_gems.bmm import failed, using einsum fallback: "
                  f"{exc}", flush=True)
            _FG_BMM = False
    if _FG_BMM is False:
        return torch.einsum("bik,bkj->bij", a, b)
    return _FG_BMM(a, b)


def _fg_bmm_out(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """[B,M,K] @ [B,K,N] into ``out`` via flag_gems.bmm_out (unified contract)."""
    global _FG_BMM_OUT
    if not _on_lpu(a, b):
        return _commit_out(out, torch.einsum("bik,bkj->bij", a, b))
    if _FG_BMM_OUT is None:
        try:
            from flag_gems import bmm_out as _fg  # evas override = Triton bmm
            _FG_BMM_OUT = _fg
        except Exception as exc:  # noqa: BLE001 — fail-safe, never breaks infer
            print(f"[gemm] flag_gems.bmm_out import failed, using staged "
                  f"fallback: {exc}", flush=True)
            _FG_BMM_OUT = False
    if _FG_BMM_OUT is False:
        batch, m, k = a.shape
        n = b.shape[-1]
        if _use_triton_bmm(batch, m, k, n):
            res = _fg_bmm(a, b)
        else:
            res = torch.einsum("bik,bkj->bij", a, b)
        return _commit_out(out, res)
    return _FG_BMM_OUT(a, b, out=out)


_HUGE_WEIGHT_WARN_BYTES = 1536 << 20  # 1.5 GiB
_huge_weight_warned = False


def _warn_huge_linear_weight(weight: torch.Tensor) -> None:
    """Warn once past 1.5 GiB, where a view sub-read materializes the whole parent."""
    if _huge_weight_warned:
        return
    nbytes = weight.numel() * weight.element_size()
    if nbytes <= _HUGE_WEIGHT_WARN_BYTES:
        return
    globals()["_huge_weight_warned"] = True
    print(
        f"[gemm] WARNING: linear weight {tuple(weight.shape)} is "
        f"{nbytes / 2**30:.2f} GiB; a transpose-view sub-read of a >1.5 GiB "
        f"parent makes LPU materialize the whole parent per call. Correct "
        f"but slow -- chunk the weight if this model is hot.",
        flush=True,
    )


def _einsum_linear(input: torch.Tensor, weight: torch.Tensor, bias=None):
    """Route LPU ``F.linear`` to FlagGems ``mm`` instead of native mm/addmm.

    N-D inputs with a shared 2-D weight are flattened to 2-D; N-D inputs with
    same-rank N-D weights use local ``einsum``; non-LPU calls, an active
    TorchFunctionMode or mismatched-rank shapes use the original ``F.linear``.
    """
    if torch._C._is_torch_function_mode_enabled():
        return _ORIG_LINEAR(input, weight, bias)
    if not _on_lpu(input, weight):
        return _ORIG_LINEAR(input, weight, bias)
    # Empty batch: shape-only allocation needs no kernel launch.
    if input.numel() == 0:
        out = input.new_empty((*input.shape[:-1], weight.shape[0]))
        if bias is not None:
            out = out + bias
        return out
    if input.dim() == 2 and weight.dim() == 2:
        # Kernel consumes the stride-aware transpose view without copying.
        _warn_huge_linear_weight(weight)
        out = _fg_mm(input, weight.t())
        if bias is not None:
            out = out + bias
        return out
    if input.dim() >= 3 and weight.dim() == 2:
        # Flatten leading dims to reuse the 2-D mm path (e.g. ViT projections).
        orig_shape = input.shape
        k = orig_shape[-1]
        n = weight.shape[0]
        inp_2d = input.reshape(-1, k)
        out_2d = _einsum_linear(inp_2d, weight, bias)
        return out_2d.reshape(*orig_shape[:-1], n)
    if input.dim() == weight.dim() and input.dim() >= 3:
        # Per-batch weights: bmk, bnk -> bmn.
        orig_shape = input.shape
        m, k = orig_shape[-2], orig_shape[-1]
        b = input.numel() // (m * k)
        inp = input.reshape(b, m, k)
        wt = weight.reshape(b, weight.shape[-2], weight.shape[-1])
        out = torch.einsum("bmk,bnk->bmn", inp, wt)
        out = out.reshape(*orig_shape[:-2], m, weight.shape[-2])
        if bias is not None:
            out = out + bias
        return out
    return _ORIG_LINEAR(input, weight, bias)


def _einsum_matmul(*args, **kwargs):
    """Route LPU 2-D ``matmul`` to ``mm`` and same-batch 3-D to gated ``bmm``.

    Non-LPU calls, an active TorchFunctionMode, broadcasting batch dims,
    mixed-rank and higher-rank inputs use the original ``torch.matmul``.
    """
    if torch._C._is_torch_function_mode_enabled():
        return _ORIG_MATMUL(*args, **kwargs)
    if not _on_lpu(*args):
        return _ORIG_MATMUL(*args, **kwargs)
    if (
        len(args) == 2
        and not kwargs
        and isinstance(args[0], torch.Tensor)
        and isinstance(args[1], torch.Tensor)
    ):
        a, b = args
        if a.dim() == 2 and b.dim() == 2:
            return _fg_mm(a, b)
        if a.dim() == 3 and b.dim() == 3 and a.shape[0] == b.shape[0]:
            batch, m, k = a.shape
            n = b.shape[-1]
            if _use_triton_bmm(batch, m, k, n):
                return _fg_bmm(a, b)
            return torch.einsum("bik,bkj->bij", a, b)
    return _ORIG_MATMUL(*args, **kwargs)


def _orig_mm(input, mat2, out=None, out_dtype=None):
    """Call saved ``torch.mm`` omitting ``out_dtype`` when None (torch 2.11 raises)."""
    if out_dtype is None:
        return _ORIG_MM(input, mat2, out=out)
    return _ORIG_MM(input, mat2, out=out, out_dtype=out_dtype)


def _einsum_mm(input: torch.Tensor, mat2: torch.Tensor, *, out=None, out_dtype=None):
    """Route LPU 2-D ``torch.mm`` to FlagGems ``mm``/``mm_out``.

    For bf16/fp16 operands with ``out_dtype=torch.float32``, upcast to fp32
    before ``mm`` so accumulation rounds once into the wider output (casting
    after ``mm`` would round twice). Non-LPU calls, an active TorchFunctionMode
    and non-2-D inputs use the original ``torch.mm``.
    """
    if torch._C._is_torch_function_mode_enabled():
        return _orig_mm(input, mat2, out=out, out_dtype=out_dtype)
    if not _on_lpu(input, mat2):
        return _orig_mm(input, mat2, out=out, out_dtype=out_dtype)
    if input.dim() == 2 and mat2.dim() == 2:
        if out is not None:
            _check_out_device(input, out)
        if (out_dtype is not None and out_dtype == torch.float32
                and input.dtype in (torch.bfloat16, torch.float16)
                and mat2.dtype == input.dtype):
            a = input.to(torch.float32)
            b = mat2.to(torch.float32)
            if out is not None:
                return _fg_mm_out(a, b, out)
            return _fg_mm(a, b)
        if out is not None and (
            out_dtype is None
            or (out_dtype == input.dtype and mat2.dtype == input.dtype)
        ):
            return _fg_mm_out(input, mat2, out)  # mat2 is [K,N]
        res = _fg_mm(input, mat2)
        if out_dtype is not None:
            res = res.to(out_dtype)
        if out is not None:
            if out.dtype != res.dtype:
                raise RuntimeError(
                    f"Expected out tensor to have dtype {res.dtype}, "
                    f"but got {out.dtype} instead"
                )
            return _commit_out(out, res)
        return res
    return _orig_mm(input, mat2, out=out, out_dtype=out_dtype)


def _einsum_bmm(input: torch.Tensor, mat2: torch.Tensor, *, out=None):
    """Route LPU 3-D ``bmm`` to FlagGems ``bmm``/``bmm_out``.

    Without ``out``, products above the size gate use ``bmm`` and small ones
    use ``einsum``; with ``out`` the call goes to ``bmm_out`` (or staged result
    if import failed). Non-LPU calls, an active TorchFunctionMode and non-3-D
    inputs use the original ``torch.bmm``.
    """
    if torch._C._is_torch_function_mode_enabled():
        return _ORIG_BMM(input, mat2, out=out)
    if not _on_lpu(input, mat2):
        return _ORIG_BMM(input, mat2, out=out)
    if input.dim() == 3 and mat2.dim() == 3:
        if out is not None:
            _check_out_device(input, out)
            return _fg_bmm_out(input, mat2, out)
        b, m, k = input.shape
        n = mat2.shape[-1]
        if _use_triton_bmm(b, m, k, n):
            return _fg_bmm(input, mat2)
        return torch.einsum("bik,bkj->bij", input, mat2)
    return _ORIG_BMM(input, mat2, out=out)


def patch_gemm() -> None:
    """Rebind ``F.linear`` and ``torch.matmul``/``mm``/``bmm`` to the LPU GEMM paths."""
    global _ORIG_LINEAR, _ORIG_MATMUL, _ORIG_MM, _ORIG_BMM
    if _PATCHED:
        return
    _ORIG_LINEAR = _F.linear
    _ORIG_MATMUL = torch.matmul
    _ORIG_MM = torch.mm
    _ORIG_BMM = torch.bmm
    bind_attribute(_F, "linear", _einsum_linear)
    bind_attribute(torch, "matmul", _einsum_matmul)
    bind_attribute(torch, "mm", _einsum_mm)
    bind_attribute(torch, "bmm", _einsum_bmm)
    globals()["_PATCHED"] = True
