# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contract tests for the Ascend dispatch backend facade.

``AscendBackend``
(vllm_fl/dispatch/backends/vendor/ascend/ascend.py) is the vendor facade
for Huawei Ascend NPUs: availability probing, the attention backend
selector and seven operator delegation seams. Importing the real vendor
package pulls the NPU stack, so the source is loaded standalone with a
custom ``__import__`` that substitutes the dispatch base module, and the
delegation seams resolve their implementation imports from fake modules
injected into ``sys.modules``.
"""

import builtins
import importlib.util
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

_REPO_ROOT = Path(__file__).parents[3]
_VENDOR_PACKAGE = "vllm_fl.dispatch.backends.vendor.ascend"

_DEFAULT_ATTENTION_PATH = (
    "vllm_fl.dispatch.backends.vendor.ascend.impl.attention.AscendAttentionBackend"
)
_MLA_ATTENTION_PATH = (
    "vllm_fl.dispatch.backends.vendor.ascend.impl.attention.AscendMLABackend"
)


def _load_backend_source():
    spec = importlib.util.spec_from_file_location(
        f"{_VENDOR_PACKAGE}.ascend",
        _REPO_ROOT / "vllm_fl/dispatch/backends/vendor/ascend/ascend.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)

    base_module = ModuleType("vllm_fl.dispatch.backends.base")

    class Backend(ABC):
        """Minimal stand-in for the dispatch backend base contract."""

        @abstractmethod
        def is_available(self) -> bool:
            """Availability probe required from every backend."""

        @property
        @abstractmethod
        def name(self) -> str:
            """Backend identifier required from every backend."""

        @property
        def vendor(self) -> str | None:
            """Optional vendor identity kept from the real base class."""
            return None

    base_module.Backend = Backend
    real_import = builtins.__import__

    def source_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "vllm_fl.dispatch.backends.base" and level == 0:
            assert tuple(fromlist) == ("Backend",)
            return base_module
        if level == 1:
            injected = sys.modules.get(f"{_VENDOR_PACKAGE}.{name}")
            if injected is not None:
                return injected
        return real_import(name, globals, locals, fromlist, level)

    module.__dict__["__builtins__"] = {**vars(builtins), "__import__": source_import}
    spec.loader.exec_module(module)
    return module


_LOADED = False


def _load_under_test():
    """Load the Ascend facade source once, at test time (never at collection)."""
    global _LOADED, ascend_backend, AscendBackend
    if _LOADED:
        return
    ascend_backend = _load_backend_source()
    AscendBackend = ascend_backend.AscendBackend
    _LOADED = True


@pytest.fixture(autouse=True)
def _under_test():
    _load_under_test()
    yield


def _inject_impl_module(monkeypatch, submodule, **symbols):
    """Register a fake implementation module for a delegation seam."""
    name = f"{_VENDOR_PACKAGE}.impl.{submodule}"
    module = ModuleType(name)
    for symbol, value in symbols.items():
        setattr(module, symbol, value)
    monkeypatch.setitem(sys.modules, name, module)
    parent_name, _, child = name.rpartition(".")
    parent = sys.modules.get(parent_name)
    if parent is not None:
        monkeypatch.setattr(parent, child, module, raising=False)
    return module


def test_backend_facade_identity():
    backend = AscendBackend()

    assert backend.name == "ascend"
    assert backend.vendor == "ascend"
    assert isinstance(backend, ascend_backend.Backend)


@pytest.mark.parametrize(
    "npu_available,device_count,expected",
    [(True, 2, True), (False, 5, False), (True, 0, False)],
)
def test_is_available_probes_npu_stack(
    monkeypatch, npu_available, device_count, expected
):
    monkeypatch.setattr(AscendBackend, "_available", None)
    fake_torch = SimpleNamespace(
        npu=SimpleNamespace(
            is_available=lambda: npu_available,
            device_count=lambda: device_count,
        )
    )
    monkeypatch.setattr(ascend_backend, "torch", fake_torch)

    assert AscendBackend().is_available() is expected
    assert AscendBackend._available is expected


def test_is_available_serves_cached_class_state_without_probing(monkeypatch):
    # A torch namespace without an ``npu`` attribute makes any probe fail,
    # so both calls prove the cached class state short-circuits the probe.
    monkeypatch.setattr(ascend_backend, "torch", SimpleNamespace())
    monkeypatch.setattr(AscendBackend, "_available", True)
    assert AscendBackend().is_available() is True
    monkeypatch.setattr(AscendBackend, "_available", False)
    assert AscendBackend().is_available() is False


def test_attention_backend_rejects_mla_with_sparse():
    with pytest.raises(
        NotImplementedError, match="MLA with sparse attention is not implemented"
    ):
        AscendBackend().attention_backend(use_mla=True, use_sparse=True)


@pytest.mark.parametrize("use_sparse", [False, True])
def test_attention_backend_returns_native_attention_path(use_sparse):
    # Sparse attention without MLA stays on the default backend path.
    assert AscendBackend().attention_backend(use_sparse=use_sparse) == (
        _DEFAULT_ATTENTION_PATH
    )


def test_attention_backend_returns_native_mla_path():
    assert AscendBackend().attention_backend(use_mla=True) == _MLA_ATTENTION_PATH


def test_gdn_decode_seam_forwards_arguments(monkeypatch):
    calls = []

    def recorded_gdn_decode(*args, **kwargs):
        calls.append((args, kwargs))
        return "gdn-decode-result"

    _inject_impl_module(monkeypatch, "gdn_reference", gdn_decode=recorded_gdn_decode)

    result = AscendBackend().gdn_decode(1, "tokens", expert=7)

    assert calls == [((1, "tokens"), {"expert": 7})]
    assert result == "gdn-decode-result"


def test_gdn_prefill_seam_forwards_arguments(monkeypatch):
    calls = []

    def recorded_gdn_prefill(*args, **kwargs):
        calls.append((args, kwargs))
        return "gdn-prefill-result"

    _inject_impl_module(monkeypatch, "gdn_reference", gdn_prefill=recorded_gdn_prefill)

    result = AscendBackend().gdn_prefill("states", 4, mode="fused")

    assert calls == [(("states", 4), {"mode": "fused"})]
    assert result == "gdn-prefill-result"


def test_fused_experts_seam_forwards_arguments(monkeypatch):
    calls = []

    def recorded_fused_experts(*args, **kwargs):
        calls.append((args, kwargs))
        return "fused-experts-result"

    _inject_impl_module(
        monkeypatch, "fused_moe", fused_experts_impl=recorded_fused_experts
    )

    result = AscendBackend().fused_experts("hidden", "weights", top_k=8)

    assert calls == [(("hidden", "weights"), {"top_k": 8})]
    assert result == "fused-experts-result"


def test_topk_softmax_seam_forwards_positional_arguments(monkeypatch):
    calls = []

    def recorded_topk_softmax(*args, **kwargs):
        calls.append((args, kwargs))
        return "topk-softmax-result"

    _inject_impl_module(monkeypatch, "fused_moe", topk_softmax=recorded_topk_softmax)

    result = AscendBackend().topk_softmax("weights", "ids", "indices", "gating", True)

    assert calls == [
        (("weights", "ids", "indices", "gating", True), {}),
    ]
    assert result == "topk-softmax-result"


def test_silu_and_mul_seam_forwards_layer_and_tensor(monkeypatch):
    calls = []

    def recorded_silu_and_mul(*args, **kwargs):
        calls.append((args, kwargs))
        return "silu-and-mul-result"

    _inject_impl_module(
        monkeypatch, "activation", silu_and_mul_ascend=recorded_silu_and_mul
    )

    result = AscendBackend().silu_and_mul("layer", "tensor-input")

    assert calls == [(("layer", "tensor-input"), {})]
    assert result == "silu-and-mul-result"


def test_rms_norm_seam_forwards_optional_residual(monkeypatch):
    calls = []

    def recorded_rms_norm(*args, **kwargs):
        calls.append((args, kwargs))
        return "rms-norm-result"

    _inject_impl_module(monkeypatch, "normalization", rms_norm_ascend=recorded_rms_norm)

    backend = AscendBackend()
    backend.rms_norm("layer", "x-tensor")
    backend.rms_norm("layer", "x-tensor", "residual")

    assert calls == [
        (("layer", "x-tensor", None), {}),
        (("layer", "x-tensor", "residual"), {}),
    ]


def test_rotary_embedding_seam_forwards_keywords(monkeypatch):
    calls = []

    def recorded_rotary(*args, **kwargs):
        calls.append((args, kwargs))
        return "query-out", "key-out"

    _inject_impl_module(monkeypatch, "rotary", rotary_embedding_ascend=recorded_rotary)

    backend = AscendBackend()
    positional = ("layer", "query", "key", "cos", "sin", "positions")
    backend.rotary_embedding(*positional)
    backend.rotary_embedding(*positional, rotary_interleaved=True, inplace=False)

    assert calls == [
        (positional, {"rotary_interleaved": False, "inplace": True}),
        (positional, {"rotary_interleaved": True, "inplace": False}),
    ]
    assert backend.rotary_embedding(*positional) == ("query-out", "key-out")
