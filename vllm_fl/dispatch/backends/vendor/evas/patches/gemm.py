# Copyright (c) 2026 BAAI. All rights reserved.
"""Route bare 2-D GEMM to the FlagGems evas Triton mm kernel on LPU.

The native path is numerically wrong; ``torch.bmm`` goes to the FlagGems bmm
kernel, and einsum stays only as the import-failure fallback.
"""

import torch
import torch.nn.functional as _F

from ._patch_utils import record_binding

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
    """Whether every operand lives on LPU.

    The patched entries are process-wide, so a CPU-side call (a unit test, a
    host reference, an offload path) must not reach the kernels: the kernel
    would raise on the non-LPU tensor and latch the whole process onto the
    einsum fallback.
    """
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
    """Warn once when a linear weight crosses the LPU view-materialization limit.

    Past 1.5 GiB, a view sub-read of the parent makes LPU materialize the
    whole parent per call: still correct, but the direct-view path stops being
    cheap. The largest weight in the tree (GLM-5.2 lm_head, ~1.45 GiB) stays
    below it, so this is a tripwire, not a fallback.
    """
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
    """Drop-in replacement for torch.nn.functional.linear on LPU.

    The 2D hot path goes through the FlagGems evas Triton mm on the weight's
    [K, N] transpose view (no copy). Batched (N-D input + 2D weight) and
    per-batch-weight (N-D input + N-D weight) cases keep a local einsum: they
    are not on the model forward and flag_gems.mm is 2D-only. None of these
    paths may land on LPU's broken native mm/addmm (NaN / "addmm expected self
    and other matched shape").

    When a TorchFunctionMode is active (e.g. io_dumper), delegate to the
    original F.linear so the mode can intercept it.
    """
    if torch._C._is_torch_function_mode_enabled():
        return _ORIG_LINEAR(input, weight, bias)
    # The rebind is process-wide; a CPU/other-device call must keep the
    # original semantics (einsum only fixes LPU's broken native GEMM).
    if not _on_lpu(input, weight):
        return _ORIG_LINEAR(input, weight, bias)
    # An empty batch has no rows to split: the batched path below divides by
    # m*k, and the LPU kernels have nothing to launch.  Return the correctly
    # shaped empty result instead (native linear is safe here -- no compute).
    if input.numel() == 0:
        out = input.new_empty((*input.shape[:-1], weight.shape[0]))
        if bias is not None:
            out = out + bias
        return out
    if input.dim() == 2 and weight.dim() == 2:
        # [M, K] @ [N, K]^T -> [M, N] through the FlagGems evas Triton GEMM.
        # The kernel is stride-aware, so the [K, N] transpose view is consumed
        # directly: no transposed copy, no column slabs, one launch per linear.
        _warn_huge_linear_weight(weight)
        out = _fg_mm(input, weight.t())
        if bias is not None:
            out = out + bias
        return out
    if input.dim() >= 3 and weight.dim() == 2:
        # Batched linear with a shared weight: [*, K] @ [N, K]^T -> [*, N].
        # Flatten leading dims into 2-D and reuse the 2-D flag_gems.mm fast
        # path so ViT projections (qkv/proj/mlp/merger) run on dual-die Triton
        # instead of 3-D torch.einsum.
        orig_shape = input.shape
        k = orig_shape[-1]
        n = weight.shape[0]
        inp_2d = input.reshape(-1, k)
        out_2d = _einsum_linear(inp_2d, weight, bias)
        return out_2d.reshape(*orig_shape[:-1], n)
    if input.dim() == weight.dim() and input.dim() >= 3:
        # Per-batch weights: [B, M, K] @ [B, N, K] -> [B, M, N].
        orig_shape = input.shape
        m, k = orig_shape[-2], orig_shape[-1]
        b = input.numel() // (m * k)
        inp = input.reshape(b, m, k)
        wt = weight.reshape(b, weight.shape[-2], weight.shape[-1])
        # bmk, bnk -> bmn
        out = torch.einsum("bmk,bnk->bmn", inp, wt)
        out = out.reshape(*orig_shape[:-2], m, weight.shape[-2])
        if bias is not None:
            out = out + bias
        return out
    # Truly exotic shapes (e.g. mismatched batched dims) — preserve shape
    # semantics via the original implementation rather than guessing. This may
    # be wrong on LPU, but such cases do not occur in the model forward.
    return _ORIG_LINEAR(input, weight, bias)


def _einsum_matmul(*args, **kwargs):
    """Route torch.matmul through the FlagGems evas Triton GEMMs on LPU.

    2D x 2D goes to flag_gems.mm. 3D x 3D with the same batch dimension is
    exactly bmm, so it goes to the same gate as ``_einsum_bmm``
    (flag_gems.bmm when large, einsum when small); batched matmul with
    broadcasting batch dims, mixed 2D/3D operands and higher ranks stay on the
    original torch.matmul, whose native path is unverified for them.

    When a TorchFunctionMode is active (e.g. io_dumper), delegate to the
    original torch.matmul so the mode can intercept it.  The patched
    inline function would otherwise bypass the __torch_function__ protocol.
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
            # B is [K, N] — flag_gems.mm expects exactly that layout.
            return _fg_mm(a, b)
        if a.dim() == 3 and b.dim() == 3 and a.shape[0] == b.shape[0]:
            # Same batch dim = bmm semantics; share its gate and fail-safe.
            batch, m, k = a.shape
            n = b.shape[-1]
            if _use_triton_bmm(batch, m, k, n):
                return _fg_bmm(a, b)
            return torch.einsum("bik,bkj->bij", a, b)
    return _ORIG_MATMUL(*args, **kwargs)


def _orig_mm(input, mat2, out=None, out_dtype=None):
    """Call the saved ``torch.mm`` with the kwargs it actually accepts.

    torch 2.11 raises when ``out_dtype=None`` is passed explicitly, so the
    delegating paths must omit the kwarg rather than forward the default.
    """
    if out_dtype is None:
        return _ORIG_MM(input, mat2, out=out)
    return _ORIG_MM(input, mat2, out=out, out_dtype=out_dtype)


def _einsum_mm(input: torch.Tensor, mat2: torch.Tensor, *, out=None, out_dtype=None):
    """Route torch.mm through the FlagGems evas Triton GEMM on LPU.

    ``out`` goes through ``flag_gems.mm_out`` so the EVAS out-tensor contract
    (resize of empty/wrong-shaped out, non-contiguous staging, dtype/device
    checks, overlap rejection, alias safety) lives in FlagGems instead of a
    local ``out.copy_``.  A ``flag_gems.mm_out`` import failure falls back to
    the staged result with the same resize-before-copy behavior.

    ``out_dtype`` (torch 2.11 mm API, e.g. the DSV4 compressor's
    ``torch.mm(..., out_dtype=torch.float32)``) asks for the accumulation to
    be written at that precision.  Casting a bf16/fp16 result afterwards
    rounds twice (the Triton kernel writes ``C.dtype``); the evas mm kernel
    already accumulates in fp32 and writes the operands' promoted dtype, so
    upcasting the operands to fp32 when a wider output is requested keeps the
    single-rounding contract (bf16 ``1 + 2^-8`` stays ``1.00390625`` instead
    of collapsing to ``1.0``).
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
    """Route torch.bmm for 3D x 3D on LPU.

    Batched or wide products without ``out`` go through the FlagGems evas
    Triton bmm kernel (flag_gems.bmm); small ones stay on einsum, which was
    measurably faster there.  With ``out`` the call goes through
    ``flag_gems.bmm_out`` so the EVAS out-tensor contract is shared with
    FlagGems.  Neither the LPU native kernel nor the einsum-only safety net is
    left on the path: the native kernel is the ~80x slow one and einsum pays
    per batch, which is what made this worth wiring.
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
    """Replace LPU's broken 2D GEMM with the FlagGems evas Triton mm path.

    Patches F.linear, torch.matmul, torch.mm, and torch.bmm.  The first three
    are on the model hot path and route through ``_fg_mm`` (flag_gems.mm, with
    a local einsum only as the fail-safe); torch.bmm routes through
    ``_fg_bmm`` (flag_gems.bmm) for batched or wide products and keeps einsum
    for small ones.  Calls with ``out=`` go through ``flag_gems.mm_out`` /
    ``flag_gems.bmm_out`` for the shared EVAS out-tensor contract.
    """
    global _ORIG_LINEAR, _ORIG_MATMUL, _ORIG_MM, _ORIG_BMM
    if _PATCHED:
        return
    _ORIG_LINEAR = _F.linear
    _ORIG_MATMUL = torch.matmul
    _ORIG_MM = torch.mm
    _ORIG_BMM = torch.bmm
    record_binding(_F, "linear")
    _F.linear = _einsum_linear
    record_binding(torch, "matmul")
    torch.matmul = _einsum_matmul
    record_binding(torch, "mm")
    torch.mm = _einsum_mm
    record_binding(torch, "bmm")
    torch.bmm = _einsum_bmm
    globals()["_PATCHED"] = True
