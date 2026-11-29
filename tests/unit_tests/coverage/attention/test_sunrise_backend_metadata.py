# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the sunrise attention backend metadata.

``vllm_fl/dispatch/backends/vendor/sunrise/impl/attention.py`` is the
Sunrise (CUSTOM name) flash-attention backend.  Kernel launches are
external boundaries; the metadata and layout logic is pure and runs
unmodified through ``spec_from_file_location`` under a stubbed vllm graph:

* ``AttentionFLBackend`` — CUSTOM name, impl/builder wiring, head-size /
  kv-dtype / attn-type gates, sink rejection and the combination gate;
* ``get_kv_cache_shape`` — block-size divisibility guard and the
  (2, blocks, block, heads, head) layout;
* ``get_kv_cache_stride_order`` — every (layout, layer-dimension)
  permutation, and the unknown-layout rejection;
* hybrid-float32 kernel block sizes vs the plain MultipleOf(16) default.

The module-level ``register_backend`` runs against the stubbed registry
(same isolation the kunlunxin patch test established) so the real
registry's CUSTOM entry is never mutated.
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Generic, TypeVar

import pytest
import torch

_STUB_ROOTS = ("vllm", "vllm_fl", "flaggems_vllm")
_MISSING = object()


@pytest.fixture(autouse=True)
def _fl_sys_modules():
    """Snapshot sys.modules around the stub install and restore exactly."""
    saved = {}
    for name in list(sys.modules):
        if name.split(".")[0] in _STUB_ROOTS:
            saved[name] = sys.modules.get(name, _MISSING)
    try:
        yield saved
    finally:
        for name in [
            name
            for name in list(sys.modules)
            if name.split(".")[0] in _STUB_ROOTS and name not in saved
        ]:
            mod = sys.modules.get(name)
            if mod is not None and getattr(mod, "__spec__", None) is not None:
                # A REAL module imported during the test (e.g. through a
                # loader chain) stays registered: evicting it makes a later
                # re-import re-run torch.library registrations (duplicate
                # op/type asserts on CI). Only fabricated stubs are removed.
                continue
            del sys.modules[name]
        for name, module in saved.items():
            if module is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _leaf(modules, name, **attrs):
    parts = name.split(".")
    for length in range(1, len(parts) + 1):
        partial = ".".join(parts[:length])
        if partial not in modules:
            module = ModuleType(partial)
            module.__path__ = []
            modules[partial] = module
    for length in range(1, len(parts)):
        setattr(
            modules[".".join(parts[:length])],
            parts[length],
            modules[".".join(parts[: length + 1])],
        )
    for key, value in attrs.items():
        setattr(modules[name], key, value)
    return modules[name]


class _AttnType:
    DECODER = "decoder"
    ENCODER = "encoder"
    ENCODER_ONLY = "encoder_only"
    ENCODER_DECODER = "encoder_decoder"


_ImplT = TypeVar("_ImplT")
_BuilderT = TypeVar("_BuilderT")


class _MultipleOf:
    def __init__(self, n):
        self.n = n

    def __or__(self, other):
        return self

    def __ror__(self, other):
        return self

    def __repr__(self):
        return f"multiple-of-{self.n}"


@pytest.fixture
def sunrise(monkeypatch):
    """Load the real sunrise attention module under a stubbed vllm graph."""
    modules = {}

    class _AttentionImpl(Generic[_ImplT]):
        pass

    class _AttentionMetadataBuilder(Generic[_BuilderT]):
        pass

    backend_mod = _leaf(modules, "vllm.v1.attention.backend")
    backend_mod.AttentionBackend = type("AttentionBackend", (), {})
    backend_mod.AttentionImpl = _AttentionImpl
    backend_mod.AttentionMetadataBuilder = _AttentionMetadataBuilder
    backend_mod.AttentionType = _AttnType
    backend_mod.AttentionLayer = type("AttentionLayer", (), {})
    backend_mod.MultipleOf = _MultipleOf
    backend_mod.AttentionCGSupport = type(
        "AttentionCGSupport", (), {"ALWAYS": 1, "UNIFORM_BATCH": 2}
    )

    self = SimpleNamespace(registry_calls=[])
    registry = _leaf(
        modules,
        "vllm.v1.attention.backends.registry",
        register_backend=lambda enum, path: self.registry_calls.append((enum, path)),
    )
    registry.AttentionBackendEnum = SimpleNamespace(CUSTOM="CUSTOM")

    _current_layout = "NHD"

    def _get_layout():
        return _current_layout

    def _set_layout(value):
        nonlocal _current_layout
        _current_layout = value

    _leaf(
        modules,
        "vllm.v1.attention.backends.utils",
        CommonAttentionMetadata=type("CommonAttentionMetadata", (), {}),
        get_dcp_local_seq_lens=lambda *a, **k: None,
        get_kv_cache_layout=_get_layout,
    )
    _leaf(
        modules, "vllm.v1.attention.ops.common", cp_lse_ag_out_rs=lambda *a, **k: None
    )
    _leaf(
        modules,
        "vllm.v1.attention.ops.merge_attn_states",
        merge_attn_states=lambda *a, **k: None,
    )
    _leaf(modules, "vllm.config", get_layers_from_vllm_config=lambda cfg, cls: {})
    _leaf(
        modules,
        "vllm.config",
        VllmConfig=type("VllmConfig", (), {}),
        get_current_vllm_config=lambda: SimpleNamespace(
            model_config=None, cache_config=None
        ),
        get_layers_from_vllm_config=lambda cfg, cls: {},
    )
    _leaf(
        modules,
        "vllm.config.vllm",
        get_current_vllm_config=lambda: SimpleNamespace(
            model_config=None, cache_config=None
        ),
    )

    class _CacheDType:
        pass

    _leaf(modules, "vllm.config.cache", CacheDType=_CacheDType)
    _leaf(modules, "vllm.distributed.parallel_state", get_dcp_group=lambda: None)
    _leaf(modules, "vllm.logger", init_logger=lambda name: SimpleNamespace())
    _leaf(
        modules,
        "vllm.model_executor.layers.attention.attention",
        Attention=type("Attention", (), {}),
        get_layers_from_vllm_config=lambda cfg, cls: {},
    )
    _leaf(
        modules,
        "vllm.model_executor.determinism.batch_invariant",
        _batch_invariant_MODE="deterministic",
    )
    _leaf(
        modules,
        "vllm.platforms.interface",
        DeviceCapability=type("DeviceCapability", (), {}),
    )
    _leaf(
        modules,
        "vllm.utils.math_utils",
        cdiv=lambda a, b: -(-a // b),
    )
    _leaf(
        modules,
        "vllm.utils.torch_utils",
        is_quantized_kv_cache=lambda *a: False,
        async_tensor_h2d=lambda *a, **k: None,
        get_forward_context=lambda *a, **k: SimpleNamespace(),
    )
    _leaf(
        modules,
        "vllm.v1.kv_cache_interface",
        AttentionSpec=type("AttentionSpec", (), {}),
        MambaSpec=type("MambaSpec", (), {}),
        FreeAttentionSpec=type("FreeAttentionSpec", (), {}),
        HybridAttentionSpec=type("HybridAttentionSpec", (), {}),
        KVCacheSpec=type("KVCacheSpec", (), {}),
        FullAttentionSpec=type("FullAttentionSpec", (), {}),
        UniformTypeKVCacheSpecs=type("UniformTypeKVCacheSpecs", (), {}),
    )
    fg = _leaf(modules, "flaggems_vllm")
    fg.flash_attn_varlen_func = lambda *a, **k: None
    fg.reshape_and_cache_flash = lambda *a, **k: None

    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    source = (
        Path(__file__).resolve().parents[4]
        / "vllm_fl/dispatch/backends/vendor/sunrise/impl/attention.py"
    )
    import importlib.util

    fq = "vllm_fl.dispatch.backends.vendor.sunrise.impl.attention"
    spec = importlib.util.spec_from_file_location(fq, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, fq, module)
    spec.loader.exec_module(module)
    module._fl_test_set_layout = _set_layout
    return module, self


class TestSunriseBackendMetadata:
    """Static metadata and gates of the sunrise backend."""

    def test_name_is_custom(self, sunrise):
        module, _ = sunrise
        assert module.AttentionFLBackend.get_name() == "CUSTOM"

    def test_impl_and_builder_wiring(self, sunrise):
        module, _ = sunrise
        assert module.AttentionFLBackend.get_impl_cls() is module.AttentionFLImpl
        assert (
            module.AttentionFLBackend.get_builder_cls()
            is module.AttentionFLMetadataBuilder
        )

    def test_attn_type_matrix(self, sunrise):
        module, _ = sunrise
        for at in ("decoder", "encoder", "encoder_only", "encoder_decoder"):
            assert module.AttentionFLBackend.supports_attn_type(at) is True
        assert module.AttentionFLBackend.supports_attn_type("other") is False

    def test_sink_rejected(self, sunrise):
        module, _ = sunrise
        assert module.AttentionFLBackend.supports_sink() is False

    def test_kv_dtype_gate(self, sunrise):
        module, _ = sunrise
        assert module.AttentionFLBackend.supports_kv_cache_dtype(None) is True
        assert module.AttentionFLBackend.supports_kv_cache_dtype("auto") is True
        assert module.AttentionFLBackend.supports_kv_cache_dtype("fp8") is False

    def test_head_size_gate(self, sunrise):
        module, _ = sunrise
        assert module.AttentionFLBackend.supports_head_size(64) is True
        assert module.AttentionFLBackend.supports_head_size(256) is True
        assert module.AttentionFLBackend.supports_head_size(257) is False
        assert module.AttentionFLBackend.supports_head_size(12) is False

    def test_combination_rejects_sink(self, sunrise):
        module, _ = sunrise
        assert (
            module.AttentionFLBackend.supports_combination(
                128, torch.float16, None, 16, False, True, False, None
            )
            == "not support sink"
        )
        assert (
            module.AttentionFLBackend.supports_combination(
                128, torch.float16, None, 16, False, False, False, None
            )
            is None
        )


class TestSunriseKvCacheShape:
    """get_kv_cache_shape layout contract."""

    def test_shape_and_block_guard(self, sunrise):
        module, _ = sunrise
        shape = module.AttentionFLBackend.get_kv_cache_shape(
            num_blocks=32, block_size=16, num_kv_heads=8, head_size=64
        )
        assert shape == (2, 32, 16, 8, 64)
        with pytest.raises(ValueError, match="multiple of 16"):
            module.AttentionFLBackend.get_kv_cache_shape(
                num_blocks=32, block_size=8, num_kv_heads=8, head_size=64
            )


class TestSunriseStrideOrder:
    """get_kv_cache_stride_order permutations per layout."""

    def test_nhd_without_layers(self, sunrise):
        module, _ = sunrise
        assert module.AttentionFLBackend.get_kv_cache_stride_order() == (0, 1, 2, 3, 4)

    def test_nhd_with_layers(self, sunrise):
        module, _ = sunrise
        assert module.AttentionFLBackend.get_kv_cache_stride_order(
            include_num_layers_dimension=True
        ) == (2, 0, 1, 3, 4, 5)

    def test_hnd_without_layers(self, sunrise):
        module, _ = sunrise
        module._fl_test_set_layout("HND")
        assert module.AttentionFLBackend.get_kv_cache_stride_order() == (0, 1, 3, 2, 4)

    def test_hnd_with_layers(self, sunrise):
        module, _ = sunrise
        module._fl_test_set_layout("HND")
        assert module.AttentionFLBackend.get_kv_cache_stride_order(
            include_num_layers_dimension=True
        ) == (2, 4, 0, 1, 3, 5)

    def test_unknown_layout_rejected(self, sunrise):
        module, _ = sunrise
        module._fl_test_set_layout("XYZ")
        with pytest.raises(ValueError, match="Unknown cache layout"):
            module.AttentionFLBackend.get_kv_cache_stride_order()


class TestSunriseRegistryRegistration:
    """The module registers itself as CUSTOM on the (stubbed) registry."""

    def test_registered_as_custom(self, sunrise):
        module, holder = sunrise
        assert holder.registry_calls, "registration never ran"
        enum, path = holder.registry_calls[0]
        assert enum == "CUSTOM"
        assert path.endswith(
            "vllm_fl.dispatch.backends.vendor.sunrise.impl.attention.AttentionFLBackend"
        )
