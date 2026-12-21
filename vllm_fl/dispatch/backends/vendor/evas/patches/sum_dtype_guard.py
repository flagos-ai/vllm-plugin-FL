# Copyright (c) 2026 BAAI. All rights reserved.
"""Keep boolean ``torch.sum`` out of the int64 store that EVAS cannot compile.

The ``evas.yaml`` whitelist routes every ``torch.sum`` overload to FlagGems
because native ``torch_lpu`` ``sum(dim=0)`` corrupts large reductions
(``docs``-recorded threshold: inner extent above 2**21). FlagGems, however,
promotes a boolean reduce to ``int64`` output, and the EVAS compiler rejects
the resulting scalar store:

    error: EVAS SDK does not preserve i64 scalar memory values; its scalar
    type conversion narrows them to i32

Reproduced on this platform (bool ``sum(dim=-1)`` under the whitelist raises
``PassManager::run failed``; the same reduce with ``dtype=torch.int32``
compiles and is exact). The first production hit was the graph-arm engine
init: vLLM's ``warmup_kernels`` calls the sampler, whose
``compute_topk_scores`` counts ``logits >= token`` with a bool reduce, so the
whole engine core failed to start.

The guard wraps the whitelisted entries before ``only_enable`` binds them
(same mechanism as ``evas_triton_guard``): a boolean input with no explicit
dtype is accumulated in ``int32`` and cast to the ``int64`` that PyTorch
semantics require. A bool reduce counts elements, so the accumulator cannot
exceed ``numel`` and int32 cannot overflow for any tensor this stack can
allocate. Non-boolean inputs pass through untouched. For the ``out=``
variants the staged result resizes ``out`` before copying, matching the
FlagGems EVAS out-tensor contract for empty and wrong-shaped outputs.

Restore condition: drop once the EVAS compiler accepts ``i64`` scalar stores
(re-run the bool branch of tests/unit_tests/test_evas_sum_route.py).
"""

from __future__ import annotations

import torch

from ._patch_utils import is_patched, mark_patched, record_binding, undo_mark, undo_to

_GATED = {"sum", "sum_out", "sum_dim", "sum_dim_out"}
_APPLIED = False


def _commit_bool_out(tmp: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Commit a staged bool-sum result honoring the FlagGems out= contract."""
    if tuple(out.shape) != tuple(tmp.shape):
        out.resize_(tmp.shape)
    if tmp.numel() > 0:
        out.copy_(tmp.to(out.dtype))
    return out


def _check_bool_out_device(inp: torch.Tensor, out: torch.Tensor) -> None:
    if out.device != inp.device:
        raise RuntimeError(
            f"Expected out tensor to be on device {inp.device}, "
            f"but got {out.device}"
        )


def _wrap(name, orig):
    if name == "sum":

        def fn(inp, *, dtype=None):
            if inp.dtype is torch.bool and dtype is None:
                return orig(inp, dtype=torch.int32).to(torch.int64)
            return orig(inp, dtype=dtype)

    elif name == "sum_out":

        def fn(inp, *, dtype=None, out):
            if (
                inp.dtype is torch.bool
                and dtype is None
                and isinstance(out, torch.Tensor)
            ):
                _check_bool_out_device(inp, out)
                tmp = torch.empty(0, dtype=torch.int32, device=out.device)
                orig(inp, dtype=torch.int32, out=tmp)
                return _commit_bool_out(tmp, out)
            return orig(inp, dtype=dtype, out=out)

    elif name == "sum_dim":

        def fn(inp, dim=None, keepdim=False, *, dtype=None):
            if inp.dtype is torch.bool and dtype is None:
                return orig(inp, dim, keepdim, dtype=torch.int32).to(torch.int64)
            return orig(inp, dim, keepdim, dtype=dtype)

    else:  # sum_dim_out

        def fn(inp, dim=None, keepdim=False, *, dtype=None, out):
            if (
                inp.dtype is torch.bool
                and dtype is None
                and isinstance(out, torch.Tensor)
            ):
                _check_bool_out_device(inp, out)
                tmp = torch.empty(0, dtype=torch.int32, device=out.device)
                orig(inp, dim, keepdim, dtype=torch.int32, out=tmp)
                return _commit_bool_out(tmp, out)
            return orig(inp, dim, keepdim, dtype=dtype, out=out)

    mark_patched(fn, "_lpu_bool_sum_guard")
    fn.__name__ = getattr(orig, "__name__", name)
    fn.__doc__ = getattr(orig, "__doc__", None)
    return fn


def _rewrap_entry(entry, cache):
    if not entry or len(entry) < 2:
        return entry
    orig = entry[1]
    if not callable(orig):
        return entry
    # The config keys are ATen overloads (``sum.dim_IntList`` -> ``sum_dim``);
    # the function name is what identifies the guard's target.
    name = getattr(orig, "__name__", "")
    if name not in _GATED or is_patched(orig, "_lpu_bool_sum_guard"):
        return entry
    wrapped = cache.get(id(orig))
    if wrapped is None:
        wrapped = _wrap(name, orig)
        cache[id(orig)] = wrapped
    return (entry[0], wrapped) + tuple(entry[2:])


def install_evas_sum_dtype_guard() -> bool:
    """Wrap the sum entries wherever ``only_enable`` can find them."""
    if _APPLIED:
        return True
    try:
        import flag_gems
    except ModuleNotFoundError:
        return False

    cache: dict[int, object] = {}
    mark = undo_mark()
    try:
        config = getattr(flag_gems, "_FULL_CONFIG", None)
        if not config:
            return False
        entries = [_rewrap_entry(entry, cache) for entry in config]
        if any(new is not old for new, old in zip(entries, config)):
            record_binding(flag_gems, "_FULL_CONFIG")
            flag_gems._FULL_CONFIG = tuple(entries)

        by_func = getattr(flag_gems, "FULL_CONFIG_BY_FUNC", None)
        if by_func:
            record_binding(flag_gems, "FULL_CONFIG_BY_FUNC")
            flag_gems.FULL_CONFIG_BY_FUNC = {
                name: [_rewrap_entry(entry, cache) for entry in items]
                for name, items in by_func.items()
            }

        for wrapped in cache.values():
            name = wrapped.__name__
            current = getattr(flag_gems, name, None)
            if callable(current) and not is_patched(current, "_lpu_bool_sum_guard"):
                record_binding(flag_gems, name)
                setattr(flag_gems, name, wrapped)
    except Exception:
        undo_to(mark)
        raise

    globals()["_APPLIED"] = True
    return True
