# Copyright (c) 2026 BAAI. All rights reserved.
"""LPU GEMM patch.

Bare 2-D GEMM (``F.linear``, ``torch.matmul``, ``torch.mm``) is numerically
wrong on LPU's native path -- verified against the CPU reference even for tiny
2x3x4 fp32 inputs. This patch routes those names to the FlagGems evas Triton
mm kernel (``flag_gems.mm``), which is correct and stride-aware: a linear
consumes the checkpoint-layout ``[N, K]`` weight as a ``[K, N]`` transpose
view, with no transposed copy and no column slabs. ``torch.bmm`` goes to the
FlagGems evas Triton bmm kernel for batched or wide shapes (measured 29x to
75x faster than the einsum it used to run) and keeps einsum for the small
ones; 3D x 3D ``torch.matmul`` with equal batch dims takes the same path.
``torch.einsum`` remains only as the fail-safe when a kernel cannot be
imported or raises. Only applied on LPU.

"""

import os

import torch
import torch.nn.functional as _F

_PATCHED = False
_ORIG_LINEAR = None
_ORIG_MATMUL = None
_ORIG_MM = None
_ORIG_BMM = None

# --- flag_gems.mm as the 2D GEMM source of truth (lazy, fail-safe) -----------
# flag_gems' evas override for torch.mm (flag_gems.runtime.backend._evas.ops.mm)
# is the Triton GEMM and the single source of truth for every 2D matmul on LPU:
# F.linear hands it the [K, N] transpose view of the checkpoint-layout weight,
# and _einsum_matmul/_einsum_mm hand it their [K, N] operand directly. Landing
# an upstream kernel improvement in _evas/ops/mm.py needs ZERO changes here.
# Lazy-imported on first call (flag_gems' __init__ toggles double-die from
# ENABLE_DOUBLE_DIE, so it must not run at module import time — it runs once
# the env is final, exactly like the existing vit.py / dsv4_compressor lazy
# flag_gems imports). Any import/API failure falls back to the local einsum
# permanently (_FG_MM=False) — a flaggems change can never break LPU inference.
_FG_MM = None  # None=untried, False=unavailable/failed, else the callable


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
    try:
        return _FG_MM(a, b)
    except Exception as exc:  # noqa: BLE001 — fail-safe, never breaks infer
        print(f"[gemm] flag_gems.mm call failed ({exc}), using einsum fallback",
              flush=True)
        _FG_MM = False
        return torch.einsum("mk,kn->mn", a, b)


# --- flag_gems.bmm for 3D x 3D (lazy, same fail-safe shape as _fg_mm) --------
# The evas Triton bmm kernel is flat in cost while the einsum this path used
# to run pays per batch: measured 2026-12-04 on card 0 (fp32, dual die),
# 64x1x128x1024 0.46 ms vs 13.35 ms (29x) and 64x1x128x4096 0.76 ms vs
# 56.9 ms (75x); einsum still wins for small batches with small tiles
# (8x8x64x64 0.09 ms vs 0.36 ms), hence the two-part gate below. Kernel
# output matched the CPU reference within 3.4e-05.
_FG_BMM = None  # None=untried, False=unavailable/failed, else the callable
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
    try:
        return _FG_BMM(a, b)
    except Exception as exc:  # noqa: BLE001 — fail-safe, never breaks infer
        print(f"[gemm] flag_gems.bmm call failed ({exc}), using einsum fallback",
              flush=True)
        _FG_BMM = False
        return torch.einsum("bik,bkj->bij", a, b)


_HUGE_WEIGHT_WARN_BYTES = 1536 << 20  # 1.5 GiB
_huge_weight_warned = False


def _warn_huge_linear_weight(weight: torch.Tensor) -> None:
    """Warn once when a linear weight crosses the LPU view-materialization limit.

    Past 1.5 GiB, a view sub-read of the parent makes LPU materialize the
    whole parent per call: still correct, but the direct-view path stops being
    cheap. The largest weight in the tree (GLM-5.2 lm_head, ~1.45 GiB) stays
    below it, so this is a tripwire, not a fallback.
    """
    global _huge_weight_warned
    if _huge_weight_warned:
        return
    nbytes = weight.numel() * weight.element_size()
    if nbytes <= _HUGE_WEIGHT_WARN_BYTES:
        return
    _huge_weight_warned = True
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
    if input.dim() == 2 and weight.dim() == 2:
        # [M, K] @ [N, K]^T -> [M, N] through the FlagGems evas Triton GEMM.
        # The kernel is stride-aware (_mm_general_body reads B through
        # stride_bk/stride_bn and _resolve_mm_weight passes a unit-stride
        # operand through untouched), so the [K, N] transpose VIEW is consumed
        # directly: no transposed copy, no column slabs, one launch per
        # linear. Measured 2026-12-04, Qwen3-8B TP1: generate 6.21 s (slab
        # cache) -> 3.78 s, decode step 0.82 -> 0.48 s, tokens identical, and
        # the ~15 GiB the slabs held went back to the KV budget. The
        # transpose-first form this replaces dates from the torch.einsum era,
        # when "mk,nk->mn" materialized the operand inside every call; the
        # Triton kernel does not.
        _warn_huge_linear_weight(weight)
        out = _fg_mm(input, weight.t())
        if bias is not None:
            out = out + bias
        return out
    if input.dim() >= 3 and weight.dim() == 2:
        # Batched linear with a shared weight: [*, M, K] @ [N, K] -> [*, M, N].
        # Flatten leading dims to a single batch, broadcast the (K, N) weight
        # across it, and run one einsum.
        n = weight.shape[0]
        m, k = input.shape[-2], input.shape[-1]
        b = input.numel() // (m * k)
        inp = input.reshape(b, m, k)
        # bmk, nk -> bmn
        out = torch.einsum("bmk,nk->bmn", inp, weight)
        out = out.reshape(*input.shape[:-2], m, n)
        if bias is not None:
            out = out + bias
        return out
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


def _einsum_mm(input: torch.Tensor, mat2: torch.Tensor, *, out=None, out_dtype=None):
    """Route torch.mm through the FlagGems evas Triton GEMM on LPU.

    ``out_dtype`` (torch 2.11 mm API, e.g. the DSV4 compressor's
    ``torch.mm(..., out_dtype=torch.float32)``) is honored by casting the
    result — the flaggems evas mm already accumulates fp32 internally for
    bf16 inputs, so the cast contract holds for the compression scores.
    """
    if torch._C._is_torch_function_mode_enabled():
        return _ORIG_MM(input, mat2, out=out, out_dtype=out_dtype)
    if input.dim() == 2 and mat2.dim() == 2:
        res = _fg_mm(input, mat2)  # mat2 is [K,N] (torch.mm layout)
        if out_dtype is not None:
            res = res.to(out_dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res
    return _ORIG_MM(input, mat2, out=out, out_dtype=out_dtype)


def _einsum_bmm(input: torch.Tensor, mat2: torch.Tensor, *, out=None):
    """Route torch.bmm for 3D x 3D on LPU.

    Batched or wide products go through the FlagGems evas Triton bmm kernel
    (flag_gems.bmm); small ones stay on einsum, which was measurably faster
    there.  Neither the LPU native kernel nor the einsum-only safety net is
    left on the path: the native kernel is the ~80x slow one and einsum pays
    per batch, which is what made this worth wiring.
    """
    if torch._C._is_torch_function_mode_enabled():
        return _ORIG_BMM(input, mat2, out=out)
    if input.dim() == 3 and mat2.dim() == 3:
        b, m, k = input.shape
        n = mat2.shape[-1]
        if _use_triton_bmm(b, m, k, n):
            res = _fg_bmm(input, mat2)
        else:
            res = torch.einsum("bik,bkj->bij", input, mat2)
        if out is not None:
            out.copy_(res)
            return out
        return res
    return _ORIG_BMM(input, mat2, out=out)


# --- debug GEMM shape profiler (env-gated, off by default) -----------------
# Placed AFTER every _einsum_* definition (so it can rebind all four names) and
# BEFORE apply_lpu_gemm_patch() (so the patch reads the WRAPPED versions and
# F.linear/torch.matmul/torch.mm/torch.bmm all route through the profiler).
#
# VLLM_FL_GEMM_PROFILE=1 wraps the 4 einsum GEMM entries to accumulate
# per-shape (M,N,K) call count + wall time in THIS process, and dumps to
# VLLM_FL_GEMM_PROFILE_OUT/gemm-<pid>.json at exit. Env-gated so the wrap is
# installed at import time in every process that imports gemm.py — including
# the vLLM EngineCore/worker processes that actually run the model forward
# (which is why a probe-side wrap in the main process never sees the GEMMs).
# Qwen3's GEMMs reach _einsum_matmul (torch.matmul) as well as _einsum_linear
# (F.linear), so ALL four entries are wrapped. Stats are only collected under
# VLLM_FL_GEMM_PROFILE=1. Zero
# behavior change when off.
_GEMM_PROFILE = os.environ.get("VLLM_FL_GEMM_PROFILE", "0") == "1"
_gemm_stats: dict[tuple[int, int, int], list] = {}

if _GEMM_PROFILE:
    import atexit
    import json as _json
    import time as _time

    print(f"[gemm-profile] enabled pid={os.getpid()} "
          f"out={os.environ.get('VLLM_FL_GEMM_PROFILE_OUT', '/tmp')}",
          flush=True)

    def _gemm_profile_wrapped(fn, input, weight, *args, **kwargs):
        _t0 = _time.perf_counter()
        out = fn(input, weight, *args, **kwargs)
        _dt = _time.perf_counter() - _t0
        try:
            _m, _k = input.shape
            _n = weight.shape[0]
            _key = (_m, _n, _k)
            _st = _gemm_stats.get(_key)
            if _st is None:
                _st = [0, 0.0]
                _gemm_stats[_key] = _st
            _st[0] += 1
            _st[1] += _dt
        except Exception:  # noqa: BLE001 — profiling must never break forward
            pass
        return out

    def _gemm_profile_dump():
        try:
            _outdir = os.environ.get("VLLM_FL_GEMM_PROFILE_OUT", "/tmp")
            os.makedirs(_outdir, exist_ok=True)
            _path = os.path.join(_outdir, f"gemm-{os.getpid()}.json")
            _data = {
                "pid": os.getpid(),
                "shapes": [
                    {"M": _k[0], "N": _k[1], "K": _k[2],
                     "calls": _v[0], "total_s": round(_v[1], 4)}
                    for _k, _v in _gemm_stats.items()
                ],
            }
            with open(_path, "w") as _f:
                _json.dump(_data, _f, indent=2)
        except Exception:  # noqa: BLE001 — best-effort debug dump
            pass

    atexit.register(_gemm_profile_dump)

    # Rebinding AFTER the originals are defined: _gemm_*_orig capture the real
    # einsum implementations; the module-level _einsum_* names become wrapped
    # versions that apply_lpu_gemm_patch() will install into F.linear etc.
    _gemm_linear_orig = _einsum_linear
    _gemm_matmul_orig = _einsum_matmul
    _gemm_mm_orig = _einsum_mm
    _gemm_bmm_orig = _einsum_bmm

    def _einsum_linear(input, weight, bias=None):  # noqa: A001 — profiler wrap
        return _gemm_profile_wrapped(_gemm_linear_orig, input, weight, bias)

    def _einsum_matmul(*args, **kwargs):
        if (len(args) == 2 and isinstance(args[0], torch.Tensor)
                and isinstance(args[1], torch.Tensor)
                and args[0].dim() == 2 and args[1].dim() == 2):
            return _gemm_profile_wrapped(_gemm_matmul_orig, args[0], args[1])
        return _gemm_matmul_orig(*args, **kwargs)

    def _einsum_mm(input, mat2, *, out=None, out_dtype=None):
        # out_dtype must be forwarded: torch 2.11 mm callers pass it
        # (DSV4 compressor: torch.mm(..., out_dtype=torch.float32)); dropping it
        # made every VLLM_FL_GEMM_PROFILE=1 run TypeError on the first
        # compressor GEMM.
        return _gemm_profile_wrapped(
            _gemm_mm_orig, input, mat2, out=out, out_dtype=out_dtype
        )

    def _einsum_bmm(input, mat2, *, out=None):
        return _gemm_profile_wrapped(_gemm_bmm_orig, input, mat2, out=out)


def apply_lpu_gemm_patch() -> None:
    """Replace LPU's broken 2D GEMM with the FlagGems evas Triton mm path.

    Patches F.linear, torch.matmul, torch.mm, and torch.bmm.  The first three
    are on the model hot path and route through ``_fg_mm`` (flag_gems.mm, with
    a local einsum only as the fail-safe); torch.bmm routes through
    ``_fg_bmm`` (flag_gems.bmm) for batched or wide products and keeps einsum
    for small ones.
    """
    global _PATCHED, _ORIG_LINEAR, _ORIG_MATMUL, _ORIG_MM, _ORIG_BMM
    if _PATCHED:
        return
    _ORIG_LINEAR = _F.linear
    _ORIG_MATMUL = torch.matmul
    _ORIG_MM = torch.mm
    _ORIG_BMM = torch.bmm
    _F.linear = _einsum_linear
    torch.matmul = _einsum_matmul
    torch.mm = _einsum_mm
    torch.bmm = _einsum_bmm
    _PATCHED = True
