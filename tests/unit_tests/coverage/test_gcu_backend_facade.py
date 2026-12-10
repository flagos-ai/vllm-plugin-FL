# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the GCU dispatch facade and patch orchestrator.

``GCUBackend`` (vendor/gcu/gcu.py) is the Enflame vendor facade:
availability probing against ``torch.gcu``, the attention backend selector
and three operator delegation seams.  ``apply_gcu_patches``
(vendor/gcu/patch.py) applies the ordered list of kernel patches exactly
once.  Importing the vendor package pulls the GCU runtime, so both source
files are loaded standalone: the facade gets a fake dispatch base module,
and the patch orchestrator gets fake implementation modules whose entry
points record the call order.  Every ``sys.modules`` injection is undone
by the autouse fixture, including the parent-package attribute.
"""

import importlib.util
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_GCU_PACKAGE = "vllm_fl.dispatch.backends.vendor.gcu"
_GCU_SOURCE = _REPOSITORY_ROOT / "vllm_fl/dispatch/backends/vendor/gcu/gcu.py"
_PATCH_SOURCE = _REPOSITORY_ROOT / "vllm_fl/dispatch/backends/vendor/gcu/patch.py"

_CALLS = []


def _recorder(label):
    def _record(*args, **kwargs):
        _CALLS.append(label)

    return _record


_PATCH_SEAMS = {
    "impl.bilinear_pos_embed": {
        "apply_bilinear_pos_embed_gcu_patch": "bilinear_pos_embed"
    },
    "impl.causal_conv1d": {"apply_causal_conv1d_gcu_patch": "causal_conv1d"},
    "impl.chunk_delta_h": {"apply_chunk_delta_h_gcu_patch": "chunk_delta_h"},
    "impl.fused_recurrent_packed_decode": {
        "apply_fused_recurrent_packed_decode_gcu_patch": "packed_decode"
    },
    "impl.index_fill": {"apply_index_fill_gcu_patch": "index_fill"},
    "impl.inductor": {"apply_inductor_gcu_patch": "inductor"},
    "impl.kv_zeroer": {"apply_kv_zeroer_gcu_patch": "kv_zeroer"},
    "impl.logprob": {"apply_logprob_gcu_patch": "logprob"},
    "impl.mamba_copy": {"apply_mamba_copy_gcu_patch": "mamba_copy"},
    "impl.penalties": {"apply_penalties_gcu_patch": "penalties"},
    "impl.sampler": {"apply_sampler_cpu_detour": "sampler_cpu_detour"},
    "impl.fla_grid": {"apply_fla_grid_gcu_patch": "fla_grid"},
    "impl.fused_sigmoid_gating": {
        "apply_fused_sigmoid_gating_gcu_patch": "fused_sigmoid_gating"
    },
    "impl.moe_align_block_size": {
        "apply_moe_align_block_size_gcu_patch": "moe_align_block_size",
        "apply_topk_softmax_gcu_patch": "topk_softmax",
    },
    "impl.norm_gated_compat": {"install_rms_norm_gated_opaque": "rms_norm_gated"},
    "impl.uva_compat": {"apply_uva_unavailable_gcu_patch": "uva_unavailable"},
    "impl.reference_moe": {"apply_reference_moe_gcu_patch": "reference_moe"},
    "impl.vocab_mask": {"apply_vocab_mask_gcu_patch": "vocab_mask"},
}

_EXPECTED_ORDER = [
    "exponential",
    "bilinear_pos_embed",
    "causal_conv1d",
    "chunk_delta_h",
    "sampler_cpu_detour",
    "penalties",
    "logprob",
    "packed_decode",
    "kv_zeroer",
    "mamba_copy",
    "index_fill",
    "inductor",
    "vocab_mask",
    "fla_grid",
    "fused_sigmoid_gating",
    "reference_moe",
    "uva_unavailable",
    "rms_norm_gated",
    "moe_align_block_size",
    "topk_softmax",
]


def _load_facade():
    base_module = ModuleType("vllm_fl.dispatch.backends.base")

    class Backend(ABC):
        @abstractmethod
        def is_available(self) -> bool:
            """Availability probe required from every backend."""

        @property
        @abstractmethod
        def name(self) -> str:
            """Backend identifier required from every backend."""

        @property
        def vendor(self) -> str | None:
            return None

    base_module.Backend = Backend
    previous = sys.modules.get(base_module.__name__)
    sys.modules[base_module.__name__] = base_module
    try:
        spec = importlib.util.spec_from_file_location(
            f"{_GCU_PACKAGE}.gcu", _GCU_SOURCE
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            sys.modules.pop(base_module.__name__, None)
        else:
            sys.modules[base_module.__name__] = previous
    return module, Backend


def _load_patch():
    saved = {}
    for submodule, symbols in _PATCH_SEAMS.items():
        name = f"{_GCU_PACKAGE}.{submodule}"
        module = ModuleType(name)
        for symbol, label in symbols.items():
            setattr(module, symbol, _recorder(label))
        saved[name] = sys.modules.get(name)
        sys.modules[name] = module
    exp_name = "vllm_fl.patches.exponential_compat"
    saved[exp_name] = sys.modules.get(exp_name)
    try:
        spec = importlib.util.spec_from_file_location(
            f"{_GCU_PACKAGE}.patch", _PATCH_SOURCE
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return module


facade_module, _BaseBackend = _load_facade()
patch_module = _load_patch()
GCUBackend = facade_module.GCUBackend

_INJECTED = []


def _install_module(monkeypatch, name, module):
    parent_name, _, child = name.rpartition(".")
    parent = sys.modules.get(parent_name)
    parent_had = parent is not None and hasattr(parent, child)
    parent_previous = getattr(parent, child, None) if parent_had else None
    previous = sys.modules.get(name)
    had = name in sys.modules
    monkeypatch.setitem(sys.modules, name, module)
    if parent is not None:
        monkeypatch.setattr(parent, child, module, raising=False)
    _INJECTED.append((name, previous, had, parent, child, parent_had, parent_previous))
    return module


@pytest.fixture(autouse=True)
def _restore_injections():
    yield
    while _INJECTED:
        name, previous, had, parent, child, parent_had, parent_previous = (
            _INJECTED.pop()
        )
        if had:
            sys.modules[name] = previous
        else:
            sys.modules.pop(name, None)
        if parent is not None and parent_had:
            setattr(parent, child, parent_previous)


@pytest.fixture(autouse=True)
def _reset_calls():
    _CALLS.clear()
    yield
    _CALLS.clear()


@pytest.fixture(autouse=True)
def _fresh_patch_state(monkeypatch):
    monkeypatch.setattr(patch_module, "_patches_applied", False)
    exp_module = ModuleType("vllm_fl.patches.exponential_compat")
    exp_module.apply_exponential_compat = _recorder("exponential")
    _install_module(monkeypatch, exp_module.__name__, exp_module)


def test_facade_identity():
    backend = GCUBackend()

    assert backend.name == "gcu"
    assert backend.vendor == "gcu"
    assert isinstance(backend, _BaseBackend)


def test_is_available_reports_false_without_torch_gcu(monkeypatch):
    monkeypatch.setattr(GCUBackend, "_available", None)
    monkeypatch.setattr(facade_module, "torch", SimpleNamespace())

    assert GCUBackend().is_available() is False
    assert GCUBackend._available is False


@pytest.mark.parametrize(
    ("runtime_available", "device_count", "expected"),
    [(False, 4, False), (True, 0, False), (True, 3, True)],
)
def test_is_available_probes_runtime_and_device_count(
    monkeypatch, runtime_available, device_count, expected
):
    monkeypatch.setattr(GCUBackend, "_available", None)
    fake_gcu = SimpleNamespace(
        is_available=lambda: runtime_available,
        device_count=lambda: device_count,
    )
    monkeypatch.setattr(facade_module, "torch", SimpleNamespace(gcu=fake_gcu))

    assert GCUBackend().is_available() is expected
    assert GCUBackend._available is expected


def test_is_available_serves_cached_class_state_without_probing(monkeypatch):
    # A torch namespace without ``gcu`` makes any probe fail, so both calls
    # prove the cached class state short-circuits the runtime query.
    monkeypatch.setattr(facade_module, "torch", SimpleNamespace())
    monkeypatch.setattr(GCUBackend, "_available", True)
    assert GCUBackend().is_available() is True
    monkeypatch.setattr(GCUBackend, "_available", False)
    assert GCUBackend().is_available() is False


def test_attention_backend_rejects_sparse_mla():
    with pytest.raises(
        NotImplementedError, match="GCU does not support sparse attention yet"
    ):
        GCUBackend().attention_backend(use_mla=True, use_sparse=True)


def test_attention_backend_rejects_dense_mla():
    with pytest.raises(NotImplementedError, match="GCU does not support MLA yet"):
        GCUBackend().attention_backend(use_mla=True)


@pytest.mark.parametrize("use_sparse", [False, True])
def test_attention_backend_returns_native_attention_path(use_sparse):
    expected = "vllm_fl.dispatch.backends.vendor.gcu.impl.attention.AttentionGCUBackend"
    assert GCUBackend().attention_backend(use_sparse=use_sparse) == expected


def test_silu_and_mul_seam_forwards_layer_and_tensor(monkeypatch):
    calls = []

    def recorded(*args, **kwargs):
        calls.append((args, kwargs))
        return "silu-result"

    module = ModuleType(f"{_GCU_PACKAGE}.impl.activation")
    module.silu_and_mul_gcu = recorded
    _install_module(monkeypatch, module.__name__, module)

    assert GCUBackend().silu_and_mul("layer", "x") == "silu-result"
    assert calls == [(("layer", "x"), {})]


def test_rms_norm_seam_forwards_optional_residual(monkeypatch):
    calls = []

    def recorded(*args, **kwargs):
        calls.append((args, kwargs))
        return "rms-result"

    module = ModuleType(f"{_GCU_PACKAGE}.impl.normalization")
    module.rms_norm_gcu = recorded
    _install_module(monkeypatch, module.__name__, module)

    backend = GCUBackend()
    assert backend.rms_norm("layer", "x") == "rms-result"
    assert backend.rms_norm("layer", "x", "residual") == "rms-result"
    assert calls == [
        (("layer", "x", None), {}),
        (("layer", "x", "residual"), {}),
    ]


def test_rotary_seam_forwards_keyword_flags(monkeypatch):
    calls = []

    def recorded(*args, **kwargs):
        calls.append((args, kwargs))
        return "query-out", "key-out"

    module = ModuleType(f"{_GCU_PACKAGE}.impl.rotary")
    module.rotary_embedding_gcu = recorded
    _install_module(monkeypatch, module.__name__, module)

    backend = GCUBackend()
    positional = ("layer", "q", "k", "cos", "sin", "pos")
    assert backend.rotary_embedding(*positional) == ("query-out", "key-out")
    backend.rotary_embedding(*positional, rotary_interleaved=True, inplace=False)

    assert calls == [
        (positional, {"rotary_interleaved": False, "inplace": True}),
        (positional, {"rotary_interleaved": True, "inplace": False}),
    ]


def _patch_torch(monkeypatch, available):
    monkeypatch.setattr(
        patch_module,
        "torch",
        SimpleNamespace(gcu=SimpleNamespace(is_available=lambda: available)),
    )


def test_apply_gcu_patches_runs_every_seam_in_order(monkeypatch):
    _patch_torch(monkeypatch, True)

    patch_module.apply_gcu_patches()

    assert _CALLS == _EXPECTED_ORDER
    assert patch_module._patches_applied is True


def test_apply_gcu_patches_is_idempotent(monkeypatch):
    _patch_torch(monkeypatch, True)
    monkeypatch.setattr(patch_module, "_patches_applied", True)

    patch_module.apply_gcu_patches()

    assert _CALLS == []


def test_apply_gcu_patches_returns_without_torch_gcu(monkeypatch):
    monkeypatch.setattr(patch_module, "torch", SimpleNamespace())

    patch_module.apply_gcu_patches()

    assert _CALLS == []
    assert patch_module._patches_applied is False


def test_apply_gcu_patches_returns_when_runtime_unavailable(monkeypatch):
    _patch_torch(monkeypatch, False)

    patch_module.apply_gcu_patches()

    assert _CALLS == []
    assert patch_module._patches_applied is False


def test_apply_op_kernel_patches_alias_applies_patches(monkeypatch):
    _patch_torch(monkeypatch, True)

    patch_module.apply_op_kernel_patches()

    assert _CALLS == _EXPECTED_ORDER
    assert patch_module._patches_applied is True
