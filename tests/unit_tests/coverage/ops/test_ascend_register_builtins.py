# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the Ascend ``register_ops`` builtin registration.

``vllm_fl/dispatch/backends/vendor/ascend/register_ops.py`` builds the ten
VENDOR ``OpImpl`` descriptors for the Ascend backend, binds each function's
availability through ``_bind_is_available``, and hands the whole list to a
registry via ``register_many``. The module is loaded from source here so the
test never imports the real vendor package; the deferred relative imports
inside ``register_builtins`` and ``_grouped_moe_experts`` are answered by
per-test stub modules routed through a module-scoped ``__import__`` shim.
Every stub lives only in the test module's own state and is installed and
restored through ``monkeypatch``.
"""

import builtins
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from vllm_fl.dispatch.registry import OpRegistry
from vllm_fl.dispatch.types import BackendImplKind, BackendPriority, OpImpl

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_REGISTER_OPS_SOURCE = (
    _REPOSITORY_ROOT / "vllm_fl/dispatch/backends/vendor/ascend/register_ops.py"
)

# Deferred relative imports executed inside the loaded source, keyed by the
# (module, level) pair the IMPORT_NAME bytecode hands to __import__.
_RELATIVE_STUBS: dict[tuple[str, int], ModuleType] = {}


def _stub_relative_import(name, globals=None, locals=None, fromlist=(), level=0):
    """Answer deferred relative imports from the per-test stub map."""
    stub = _RELATIVE_STUBS.get((name, level))
    if stub is not None:
        return stub
    return builtins.__import__(name, globals, locals, fromlist, level)


_LOADED = False


def _load_under_test():
    """Load ``register_ops`` under test once, at test time (never at collection)."""
    global _LOADED, ascend_register_ops
    if _LOADED:
        return
    spec = importlib.util.spec_from_file_location(
        "_ascend_register_ops_under_test", _REGISTER_OPS_SOURCE
    )
    ascend_register_ops = importlib.util.module_from_spec(spec)
    ascend_register_ops.__dict__["__builtins__"] = {
        **vars(builtins),
        "__import__": _stub_relative_import,
    }
    spec.loader.exec_module(ascend_register_ops)
    _LOADED = True


@pytest.fixture(autouse=True)
def _under_test():
    _load_under_test()
    yield


_EXPECTED_OP_ORDER = (
    "topk_softmax",
    "silu_and_mul",
    "rms_norm",
    "rotary_embedding",
    "attention_backend",
    "grouped_moe_experts",
    "w8a8_moe_experts",
    "gdn_decode",
    "gdn_prefill",
    "fused_experts",
)
_BACKEND_METHOD_OPS = (
    "topk_softmax",
    "silu_and_mul",
    "rms_norm",
    "rotary_embedding",
    "attention_backend",
    "gdn_decode",
    "gdn_prefill",
    "fused_experts",
)


class _FakeAscendBackend:
    """Recording stand-in for ``AscendBackend`` operator methods."""

    def __init__(self, available=True):
        self.available = available
        self.availability_results = []
        self.operator_calls = []

    def is_available(self):
        self.availability_results.append(self.available)
        return self.available

    def _record(self, op_name, args, kwargs):
        self.operator_calls.append((op_name, args, kwargs))
        return f"{op_name}-invoked"

    def topk_softmax(self, *args, **kwargs):
        return self._record("topk_softmax", args, kwargs)

    def silu_and_mul(self, *args, **kwargs):
        return self._record("silu_and_mul", args, kwargs)

    def rms_norm(self, *args, **kwargs):
        return self._record("rms_norm", args, kwargs)

    def rotary_embedding(self, *args, **kwargs):
        return self._record("rotary_embedding", args, kwargs)

    def attention_backend(self, *args, **kwargs):
        return self._record("attention_backend", args, kwargs)

    def gdn_decode(self, *args, **kwargs):
        return self._record("gdn_decode", args, kwargs)

    def gdn_prefill(self, *args, **kwargs):
        return self._record("gdn_prefill", args, kwargs)

    def fused_experts(self, *args, **kwargs):
        return self._record("fused_experts", args, kwargs)


def _install_relative_stub(monkeypatch, relative_name, **attributes):
    """Install a stub module answering one level-1 relative import."""
    stub = ModuleType(f"_stub_{relative_name.replace('.', '_')}")
    for attribute, value in attributes.items():
        setattr(stub, attribute, value)
    monkeypatch.setitem(_RELATIVE_STUBS, (relative_name, 1), stub)
    return stub


def _install_ascend_backend_stub(monkeypatch, backend):
    """Install a ``.ascend`` stub whose ``AscendBackend()`` returns ``backend``.

    Returns the list recording every construction.
    """
    constructions = []

    def construct_backend():
        constructions.append(backend)
        return backend

    _install_relative_stub(monkeypatch, "ascend", AscendBackend=construct_backend)
    return constructions


def _register_into_collector(monkeypatch, backend):
    """Run ``register_builtins`` against a collecting registry."""
    _install_ascend_backend_stub(monkeypatch, backend)
    calls = []
    registry = SimpleNamespace(register_many=lambda impls: calls.append(list(impls)))
    ascend_register_ops.register_builtins(registry)
    assert len(calls) == 1
    return calls[0]


def test_register_builtins_collects_vendor_impls_in_source_order(monkeypatch):
    backend = _FakeAscendBackend()
    constructions = _install_ascend_backend_stub(monkeypatch, backend)
    calls = []
    registry = SimpleNamespace(register_many=lambda impls: calls.append(list(impls)))

    ascend_register_ops.register_builtins(registry)

    assert len(calls) == 1
    assert constructions == [backend]
    impls = calls[0]
    assert [impl.op_name for impl in impls] == list(_EXPECTED_OP_ORDER)
    for impl in impls:
        assert isinstance(impl, OpImpl)
        assert impl.impl_id == "vendor.ascend"
        assert impl.kind is BackendImplKind.VENDOR
        assert impl.priority == BackendPriority.VENDOR
        assert impl.vendor == "ascend"
    impls_by_name = {impl.op_name: impl for impl in impls}
    assert (
        impls_by_name["grouped_moe_experts"].fn.__wrapped__
        is ascend_register_ops._grouped_moe_experts
    )
    assert (
        impls_by_name["w8a8_moe_experts"].fn.__wrapped__
        is ascend_register_ops._w8a8_moe_experts
    )


def test_backend_operator_impls_delegate_through_bound_wrappers(monkeypatch):
    backend = _FakeAscendBackend()
    impls = _register_into_collector(monkeypatch, backend)
    impls_by_name = {impl.op_name: impl for impl in impls}

    for op_name in _BACKEND_METHOD_OPS:
        impl = impls_by_name[op_name]
        assert impl.fn.__name__ == op_name
        assert impl.fn.__wrapped__ == getattr(backend, op_name)
        assert impl.fn(f"{op_name}-input", flag=True) == f"{op_name}-invoked"

    assert backend.operator_calls == [
        (op_name, (f"{op_name}-input",), {"flag": True})
        for op_name in _BACKEND_METHOD_OPS
    ]


@pytest.mark.parametrize("available", [True, False])
def test_registered_impls_report_backend_availability(monkeypatch, available):
    backend = _FakeAscendBackend(available=available)
    impls = _register_into_collector(monkeypatch, backend)

    assert len(impls) == len(_EXPECTED_OP_ORDER)
    for impl in impls:
        assert impl.fn._is_available == backend.is_available
        assert impl.is_available() is available
    assert backend.availability_results == [available] * len(_EXPECTED_OP_ORDER)


def test_bind_is_available_preserves_metadata_and_delegates():
    received = []

    def guarded_operation(first, second=None):
        """Docstring preserved through the availability wrapper."""
        received.append((first, second))
        return "guarded-result"

    def availability():
        return "availability-result"

    wrapper = ascend_register_ops._bind_is_available(guarded_operation, availability)

    assert wrapper is not guarded_operation
    assert not hasattr(guarded_operation, "_is_available")
    assert wrapper.__name__ == "guarded_operation"
    assert wrapper.__doc__ == "Docstring preserved through the availability wrapper."
    assert wrapper.__wrapped__ is guarded_operation
    assert wrapper._is_available is availability

    assert wrapper("first-argument", second="second-value") == "guarded-result"
    assert received == [("first-argument", "second-value")]


def test_grouped_moe_experts_delegates_to_lazily_imported_impl(monkeypatch):
    grouped_calls = []

    def grouped_experts(*args, **kwargs):
        grouped_calls.append((args, kwargs))
        return "grouped-experts-result"

    _install_relative_stub(
        monkeypatch, "impl.grouped_moe", grouped_experts=grouped_experts
    )
    assert grouped_calls == []

    first = ascend_register_ops._grouped_moe_experts("hidden-states", expert_count=8)
    second = ascend_register_ops._grouped_moe_experts()

    assert first == "grouped-experts-result"
    assert second == "grouped-experts-result"
    assert grouped_calls == [
        (("hidden-states",), {"expert_count": 8}),
        ((), {}),
    ]


def test_register_builtins_populates_real_registry(monkeypatch):
    backend = _FakeAscendBackend()
    _install_ascend_backend_stub(monkeypatch, backend)
    registry = OpRegistry()

    ascend_register_ops.register_builtins(registry)

    assert registry.list_operators() == list(_EXPECTED_OP_ORDER)
    for op_name in _EXPECTED_OP_ORDER:
        impl = registry.get_implementation(op_name, "vendor.ascend")
        assert impl is not None
        assert impl.op_name == op_name
        assert impl.is_available() is True
    assert len(registry.get_implementations("silu_and_mul")) == 1
