# Copyright (c) 2026 BAAI. All rights reserved.
"""Contracts of the evas Triton cat/tril dense guard.

``only_enable(include=...)`` resolves operators through
``flag_gems.FULL_CONFIG_BY_FUNC`` and prefers the live ``flag_gems.<name>``
attribute, so a guard that rewrites only ``_FULL_CONFIG`` is silently bypassed.
These tests pin that all three views point at the wrapper, that the wrappers
densify every tensor they receive, and that the ``out``/in-place variants keep
their write-back semantics.
"""

import sys
import types

import torch

from vllm_fl.dispatch.backends.vendor.evas.patches import evas_triton_guard as guard


def _fake_flag_gems(config, by_func, live):
    module = types.SimpleNamespace(
        _FULL_CONFIG=config,
        FULL_CONFIG_BY_FUNC=by_func,
        **live,
    )
    return module


def _install(monkeypatch, module):
    monkeypatch.setitem(sys.modules, "flag_gems", module)
    monkeypatch.setattr(guard, "_APPLIED", False)
    monkeypatch.setattr(guard, "_MARKER_PATH", None)
    assert guard.install_evas_triton_dense_guard() is True


def test_install_rewraps_all_three_views(monkeypatch):
    def cat(tensors, dim=0):
        return torch.cat(list(tensors), dim)

    def tril(input, diagonal=0):
        return torch.tril(input, diagonal)

    def other():
        return None

    config = (("cat", cat, None), ("tril", tril, None), ("other", other, None))
    by_func = {"cat": [("cat", cat, None)], "tril": [("tril", tril, None)]}
    module = _fake_flag_gems(config, by_func, {"cat": cat, "tril": tril})
    _install(monkeypatch, module)

    wrapped = {entry[0]: entry[1] for entry in module._FULL_CONFIG}
    assert wrapped["cat"] is not cat
    assert wrapped["tril"] is not tril
    assert getattr(wrapped["cat"], "_lpu_dense_guard", False) is True
    assert wrapped["other"] is other
    # The include path reads the by-name map, and live-attribute resolution
    # would otherwise fall back to the original function.
    assert module.FULL_CONFIG_BY_FUNC["cat"][0][1] is wrapped["cat"]
    assert module.FULL_CONFIG_BY_FUNC["tril"][0][1] is wrapped["tril"]
    assert module.cat is wrapped["cat"]
    assert module.tril is wrapped["tril"]

    # A second install must not double-wrap.
    monkeypatch.setattr(guard, "_APPLIED", False)
    assert guard.install_evas_triton_dense_guard() is True
    assert module.cat is wrapped["cat"]


def test_cat_wrapper_densifies_every_input(monkeypatch):
    seen = []

    def cat(tensors, dim=0):
        return ("orig", list(tensors), dim)

    module = _fake_flag_gems((("cat", cat, None),), {}, {"cat": cat})
    _install(monkeypatch, module)
    assert module.cat is not cat
    monkeypatch.setattr(guard, "_densify", lambda t: seen.append(t) or ("dense", t))

    a, b = torch.zeros(2, 2), torch.zeros(2, 2)
    out = module.cat([a, b], 1)
    assert len(seen) == 2 and seen[0] is a and seen[1] is b
    assert out == ("orig", [("dense", a), ("dense", b)], 1)


def test_cat_out_writes_back_into_a_non_dense_out(monkeypatch):
    def cat_out(tensors, dim=0, *, out=None):
        return torch.cat(list(tensors), dim, out=out)

    module = _fake_flag_gems((("cat.out", cat_out, None),), {}, {"cat_out": cat_out})
    _install(monkeypatch, module)

    a, b = torch.ones(2, 2), torch.full((2, 2), 2.0)
    base = torch.zeros(4, 4)
    out = base[1:3]  # contiguous rows with a nonzero storage offset
    assert out.storage_offset() != 0
    result = module._FULL_CONFIG[0][1]([a, b], 1, out=out)
    assert result is out
    assert torch.equal(out, torch.cat([a, b], 1))
    assert torch.count_nonzero(base[0]) == 0 and torch.count_nonzero(base[3]) == 0


def test_tril_out_without_out_computes_and_returns(monkeypatch):
    def tril_fn(input, diagonal=0):
        return torch.tril(input, diagonal)

    module = _fake_flag_gems((("tril", tril_fn, None),), {}, {"tril": tril_fn})
    _install(monkeypatch, module)

    x = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    wrapped = module.tril
    assert torch.equal(wrapped(x), torch.tril(x))
