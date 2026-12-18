# Copyright (c) 2026 BAAI. All rights reserved.

"""Enflame S60 contracts for the GCU operator registration entry points.

``vllm_fl/dispatch/backends/vendor/gcu/register_ops.py`` builds the GCU
``OpImpl`` table and installs the ``PrivateUse1`` fallbacks for the ``_C``
mutation ops.  The enflame unit baseline never executes this module, so these
contracts drive both paths the backend takes at import time: the requested
``_C`` library fragment with its keep-alive handle, and the four vendor
operator descriptors handed to the registry.

Vendor scope: enflame-only increment under ``tests/unit_tests/coverage/``.
"""

import os
import sys
import types

import pytest

# Vendor-scope gate, following tests/unit_tests/dispatch/test_gcu_fla.py: every
# vendor CI job runs the whole ``tests/unit_tests`` tree on hardware without a
# GCU runtime, so non-enflame platforms must skip this module before its vendor
# import.
_test_platform = os.environ.get("FL_TEST_PLATFORM")
if _test_platform and _test_platform != "enflame":
    pytest.skip("GCU-specific unit tests only run on Enflame", allow_module_level=True)

import torch

from vllm_fl.dispatch.backends.vendor.gcu import register_ops
from vllm_fl.dispatch.types import BackendImplKind, BackendPriority
from vllm_fl.ops._C_ops_registry import _apply_repetition_penalties_impl


def test_bind_is_available_wraps_and_attaches_probe():
    def kernel(value):
        return value * 2

    def probe():
        return True

    bound = register_ops._bind_is_available(kernel, probe)

    assert bound(21) == 42
    assert bound.__name__ == "kernel"
    assert bound._is_available is probe


def test_c_fallback_returns_when_native_extension_imports(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm._C", types.ModuleType("vllm._C"))

    def unexpected_library(*args, **kwargs):
        raise AssertionError("_C library must not be opened when vllm._C exists")

    monkeypatch.setattr(torch.library, "Library", unexpected_library)

    register_ops._register_c_ops_privateuse1_fallbacks()


class _FakeLibrary:
    def __init__(self, namespace, kind):
        self.namespace = namespace
        self.kind = kind
        self.impls = []

    def impl(self, name, function, dispatch_key):
        self.impls.append((name, function, dispatch_key))


def test_c_fallback_registers_privateuse1_and_keeps_library_alive(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm._C", None)
    created = []

    def fake_library(namespace, kind):
        library = _FakeLibrary(namespace, kind)
        created.append(library)
        return library

    monkeypatch.setattr(torch.library, "Library", fake_library)

    register_ops._register_c_ops_privateuse1_fallbacks()

    assert len(created) == 1
    library = created[0]
    assert (library.namespace, library.kind) == ("_C", "FRAGMENT")
    assert library.impls == [
        ("apply_repetition_penalties_", _apply_repetition_penalties_impl, "PrivateUse1")
    ]
    assert register_ops._register_c_ops_privateuse1_fallbacks._lib is library


def test_c_fallback_tolerates_library_open_failure(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm._C", None)

    def broken_library(*args, **kwargs):
        raise RuntimeError("no fragment")

    monkeypatch.setattr(torch.library, "Library", broken_library)

    register_ops._register_c_ops_privateuse1_fallbacks()


class _FakeBackend:
    def __init__(self):
        self.calls = []

    def is_available(self):
        return True

    def silu_and_mul(self, obj, x):
        return ("silu_and_mul", obj, x)

    def rms_norm(self, obj, x, residual=None):
        return ("rms_norm", obj, x, residual)

    def rotary_embedding(self, obj, query, key, cos, sin, position_ids):
        return ("rotary_embedding", obj, query, key, cos, sin, position_ids)

    def attention_backend(self, obj):
        return ("attention_backend", obj)


class _FakeRegistry:
    def __init__(self):
        self.impls = None

    def register_many(self, impls):
        self.impls = list(impls)


def test_register_builtins_builds_vendor_impls_for_gcu(monkeypatch):
    backend = _FakeBackend()
    fallbacks = []
    monkeypatch.setattr(
        "vllm_fl.dispatch.backends.vendor.gcu.gcu.GCUBackend", lambda: backend
    )
    monkeypatch.setattr(
        register_ops,
        "_register_c_ops_privateuse1_fallbacks",
        lambda: fallbacks.append(True),
    )
    registry = _FakeRegistry()

    register_ops.register_builtins(registry)

    assert fallbacks == [True]
    impls = {impl.op_name: impl for impl in registry.impls}
    assert list(impls) == [
        "silu_and_mul",
        "rms_norm",
        "rotary_embedding",
        "attention_backend",
    ]
    for impl in impls.values():
        assert impl.impl_id == "vendor.gcu"
        assert impl.vendor == "gcu"
        assert impl.kind is BackendImplKind.VENDOR
        assert impl.priority == BackendPriority.VENDOR
        assert impl.is_available() is True
    assert impls["silu_and_mul"].fn("module", "x") == ("silu_and_mul", "module", "x")
    assert impls["rms_norm"].fn("module", "x") == ("rms_norm", "module", "x", None)
