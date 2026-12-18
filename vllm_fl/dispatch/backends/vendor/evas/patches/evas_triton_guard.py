# Copyright (c) 2026 BAAI. All rights reserved.
"""Densify inputs to the evas Triton cat/tril before they reach the launcher.

On LPU the native torch_lpu concatenation/triangular kernels are among the
device-side stop points of the multimodal wedge. The evas Triton
implementations are a numerically verified alternative (bitwise equal to the
CPU oracle on bf16/bool/uint8, out-of-place and in-place), but the FlagTree
launcher only accepts dense, zero-offset bases -- and framework code does pass
broadcast or offset views (``torch.stack`` lowers to ``aten::cat`` over
unsqueezed meshgrid views, for example).

This module wraps the evas host entries before ``only_enable`` binds them:
a non-dense lpu tensor argument is materialized to a dense copy first; the
``out``/in-place variants compute the result and then ``copy_`` it into the
caller tensor, so their semantics are unchanged. The wrapper is a no-op unless
the op is whitelisted.

``only_enable(include=...)`` resolves functions through
``flag_gems.FULL_CONFIG_BY_FUNC`` and prefers the live ``flag_gems.<name>``
attribute over the function captured in a config entry, so all three views
have to point at the wrapper: the ``_FULL_CONFIG`` tuples, the by-name map,
and the module attributes.
"""

from __future__ import annotations

import torch

from ._patch_utils import is_patched, mark_patched, record_binding, undo_mark, undo_to

_GATED = {"cat", "cat.out", "tril", "tril.out", "tril_"}
_APPLIED = False


def _is_dense(t: torch.Tensor) -> bool:
    return t.is_contiguous() and t.storage_offset() == 0


def _densify(t):
    if isinstance(t, torch.Tensor) and t.device.type == "lpu" and not _is_dense(t):
        dense = t.contiguous()
        if not _is_dense(dense):
            dense = dense.clone()
        return dense
    return t


def _wrap(name: str, orig):
    if is_patched(orig, "_lpu_dense_guard"):
        return orig

    if name == "cat":

        def fn(tensors, dim=0):
            return orig([_densify(t) for t in tensors], dim)

    elif name == "cat.out":

        def fn(tensors, dim=0, *, out):
            if isinstance(out, torch.Tensor) and _is_dense(out):
                return orig([_densify(t) for t in tensors], dim, out=out)
            result = orig([_densify(t) for t in tensors], dim)
            out.copy_(result)
            return out

    elif name == "tril":

        def fn(input, diagonal=0):
            return orig(_densify(input), diagonal)

    elif name == "tril.out":

        def fn(input, diagonal=0, *, out=None):
            if out is None:
                return orig(_densify(input), diagonal)
            if isinstance(out, torch.Tensor) and _is_dense(out):
                return orig(_densify(input), diagonal, out=out)
            result = orig(_densify(input), diagonal)
            out.copy_(result)
            return out

    else:  # tril_

        def fn(input, diagonal=0):
            if _is_dense(input):
                return orig(input, diagonal)
            result = orig(_densify(input), diagonal)
            input.copy_(result)
            return input

    mark_patched(fn, "_lpu_dense_guard")
    fn.__name__ = getattr(orig, "__name__", name)
    fn.__doc__ = getattr(orig, "__doc__", None)
    return fn


def _rewrap_entry(entry, cache):
    """Return ``entry`` with its function replaced by the guarded wrapper."""
    if not entry or len(entry) < 2:
        return entry
    name = entry[0]
    if name not in _GATED:
        return entry
    orig = entry[1]
    if not callable(orig):
        return entry
    wrapped = cache.get(id(orig))
    if wrapped is None:
        wrapped = _wrap(name, orig)
        cache[id(orig)] = wrapped
    return (entry[0], wrapped) + tuple(entry[2:])


def install_evas_triton_dense_guard() -> bool:
    """Wrap the evas cat/tril entries wherever ``only_enable`` can find them."""
    global _APPLIED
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

        # ``_resolve_live_override`` prefers ``getattr(flag_gems, func_name)`` when
        # it differs from the config entry; bind the wrapper there as well so the
        # resolution cannot fall back to the unwrapped original.
        for wrapped in cache.values():
            name = wrapped.__name__
            current = getattr(flag_gems, name, None)
            if callable(current) and not is_patched(current, "_lpu_dense_guard"):
                record_binding(flag_gems, name)
                setattr(flag_gems, name, wrapped)
    except Exception:
        undo_to(mark)
        raise

    _APPLIED = True
    return True
