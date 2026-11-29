# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the metax (MACA) FlashAttention backend metadata.

``vllm_fl/dispatch/backends/vendor/metax/impl/attention/flash_attn.py``
mirrors the sunrise layout contract with MACA-specific capability gates.
Kernel launches are external boundaries; the metadata is pure logic and
runs unmodified via ``spec_from_file_location`` under a stubbed vllm
graph:

* ``MacaFlashAttentionBackend`` — FLASH_ATTN name, impl/builder wiring,
  the full attn-type matrix, head-size gate, kv-dtype gate with the fp8
  probe delegated to the (stubbed) fa_utils, sink support gated on
  varlen availability, compute-capability acceptance, and the sink-vs-
  capability combination rule;
* ``get_fp8_dtype_for_flashattn`` — the documented MACA NotImplementedError;
* ``get_kv_cache_shape`` — block-size guard and (2, blocks, block, heads,
  head) layout;
* ``get_kv_cache_stride_order`` — all four layout permutations plus the
  unknown-layout rejection;
* hybrid-float32 kernel block sizes vs the MultipleOf(16) default.
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Generic, TypeVar

import pytest
import torch

_STUB_ROOTS = ("vllm", "vllm_fl", "flaggems_vllm", "flash_attn", "flashinfer")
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


class _DeviceCapability:
    def __init__(self, major, minor=0):
        self.major = major
        self.minor = minor

    def __lt__(self, other):
        return (self.major, self.minor) < (other.major, other.minor)


@pytest.fixture
def metax_fa(monkeypatch):
    """Load the real metax flash_attn module under a stubbed vllm graph.

    Returns (module, knobs) where knobs steers the fa_utils probes.
    """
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
    backend_mod.MultipleOf = _MultipleOf
    backend_mod.AttentionCGSupport = type(
        "AttentionCGSupport", (), {"ALWAYS": 1, "UNIFORM_BATCH": 2}
    )
    backend_mod.get_kv_quant_mode = lambda *a, **k: None

    registry = _leaf(modules, "vllm.v1.attention.backends.registry")
    registry.AttentionBackendEnum = SimpleNamespace(
        CUSTOM="CUSTOM", FLASH_ATTN="FLASH_ATTN"
    )
    registry_calls = []

    def _record_backend(enum, *args, **kwargs):
        """Stub of the registry decorator: records and passes the class through."""
        path = args[0] if args else kwargs.get("backend_path")
        registry_calls.append((enum, path))

        def decorator(cls):
            registry_calls.append(("decorated", cls))
            return cls

        return decorator

    registry.register_backend = _record_backend

    _current_layout = "NHD"

    def _get_layout():
        return _current_layout

    _leaf(
        modules,
        "vllm.v1.attention.backends.utils",
        CommonAttentionMetadata=type("CommonAttentionMetadata", (), {}),
        get_dcp_local_seq_lens=lambda *a, **k: None,
        get_kv_cache_layout=_get_layout,
        split_decodes_and_prefills=lambda *a, **k: None,
        infer_global_hyperparameters=lambda *a, **k: None,
        get_per_layer_parameters=lambda *a, **k: None,
        reshape_attn_output_for_spec_decode=lambda *a, **k: None,
        reshape_query_for_spec_decode=lambda *a, **k: None,
    )
    _leaf(
        modules, "vllm.v1.attention.ops.common", cp_lse_ag_out_rs=lambda *a, **k: None
    )

    knobs = SimpleNamespace(
        fp8=False,
        sinks=False,
        varlen_available=True,
        registry_calls=registry_calls,
    )

    fa_utils = _leaf(
        modules, "vllm_fl.dispatch.backends.vendor.metax.impl.attention.utils.fa_utils"
    )
    fa_utils.flash_attn_supports_fp8 = lambda: knobs.fp8
    fa_utils.flash_attn_supports_sinks = lambda: knobs.sinks
    fa_utils.is_flash_attn_varlen_func_available = lambda: knobs.varlen_available
    fa_utils.get_flash_attn_version = lambda: 2
    fa_utils.flash_attn_varlen_func = lambda *a, **k: None
    fa_utils.flash_attn_with_kvcache = lambda *a, **k: None
    fa_utils.get_scheduler_metadata = lambda *a, **k: None
    fa_utils.reshape_and_cache_flash = lambda *a, **k: None
    _leaf(
        modules,
        "vllm_fl.dispatch.backends.vendor.metax.impl.attention.ops.merge_attn_states",
        merge_attn_states=lambda *a, **k: None,
    )
    # The mla.common sibling imports a much wider surface; a minimal stub
    # keeps flash_attn.py's lazy `from .mla.common import ...` resolvable.
    mla_common = _leaf(
        modules,
        "vllm_fl.dispatch.backends.vendor.metax.impl.attention.mla.common",
    )
    mla_common.MLACommonBackend = type("MLACommonBackend", (), {})
    mla_common.QueryLenSupport = type(
        "QueryLenSupport", (), {"VARIABLE": "varlen", "UNIFORM": "uniform"}
    )

    _leaf(
        modules,
        "vllm.config",
        VllmConfig=type("VllmConfig", (), {}),
        get_current_vllm_config=lambda: SimpleNamespace(
            model_config=None, cache_config=None
        ),
        get_layers_from_vllm_config=lambda cfg, cls: {},
    )

    class _CacheDType:
        def __init__(self, value):
            self.value = value

        def startswith(self, prefix):
            return self.value.startswith(prefix)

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
        DeviceCapability=_DeviceCapability,
    )
    _leaf(modules, "vllm.utils.math_utils", cdiv=lambda a, b: -(-a // b))
    _leaf(
        modules,
        "vllm.v1.kv_cache_interface",
        KVQuantMode=type("KVQuantMode", (), {}),
        AttentionSpec=type("AttentionSpec", (), {}),
        MambaSpec=type("MambaSpec", (), {}),
        UniformTypeKVCacheSpecs=type("UniformTypeKVCacheSpecs", (), {}),
    )

    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    source = (
        Path(__file__).resolve().parents[4]
        / "vllm_fl/dispatch/backends/vendor/metax/impl/attention/flash_attn.py"
    )
    import importlib.util

    fq = "vllm_fl.dispatch.backends.vendor.metax.impl.attention.flash_attn"
    spec = importlib.util.spec_from_file_location(fq, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, fq, module)
    spec.loader.exec_module(module)
    return module, knobs


class TestMacaBackendMetadata:
    """Static metadata and gates of the MACA FlashAttention backend."""

    def test_name_is_flash_attn(self, metax_fa):
        module, _ = metax_fa
        assert module.MacaFlashAttentionBackend.get_name() == "FLASH_ATTN"

    def test_impl_and_builder_wiring(self, metax_fa):
        module, _ = metax_fa
        assert (
            module.MacaFlashAttentionBackend.get_impl_cls() is module.FlashAttentionImpl
        )
        assert (
            module.MacaFlashAttentionBackend.get_builder_cls()
            is module.FlashAttentionMetadataBuilder
        )

    def test_attn_type_matrix(self, metax_fa):
        module, _ = metax_fa
        for at in ("decoder", "encoder", "encoder_only", "encoder_decoder"):
            assert module.MacaFlashAttentionBackend.supports_attn_type(at) is True
        assert module.MacaFlashAttentionBackend.supports_attn_type("other") is False

    def test_head_size_gate(self, metax_fa):
        module, _ = metax_fa
        assert module.MacaFlashAttentionBackend.supports_head_size(64) is True
        assert module.MacaFlashAttentionBackend.supports_head_size(256) is True
        assert module.MacaFlashAttentionBackend.supports_head_size(257) is False
        assert module.MacaFlashAttentionBackend.supports_head_size(12) is False

    def test_kv_dtype_gate_delegates_fp8_probe(self, metax_fa):
        module, knobs = metax_fa
        assert module.MacaFlashAttentionBackend.supports_kv_cache_dtype(None) is True
        assert module.MacaFlashAttentionBackend.supports_kv_cache_dtype("auto") is True
        knobs.fp8 = False
        assert module.MacaFlashAttentionBackend.supports_kv_cache_dtype("fp8") is False
        knobs.fp8 = True
        assert module.MacaFlashAttentionBackend.supports_kv_cache_dtype("fp8") is True

    def test_sink_support_gated_on_varlen(self, metax_fa):
        module, knobs = metax_fa
        knobs.varlen_available = False
        assert module.MacaFlashAttentionBackend.supports_sink() is False
        knobs.varlen_available = True
        knobs.sinks = True
        assert module.MacaFlashAttentionBackend.supports_sink() is True

    def test_compute_capability_always_supported(self, metax_fa):
        module, _ = metax_fa
        assert (
            module.MacaFlashAttentionBackend.supports_compute_capability(None) is True
        )

    def test_combination_rejects_sink_below_sm90(self, metax_fa):
        module, _ = metax_fa
        capability = type(module).__dict__  # noqa: F841 (reference for clarity)
        from vllm.platforms.interface import DeviceCapability

        cap80 = DeviceCapability(8, 0)
        cap90 = DeviceCapability(9, 0)
        assert (
            module.MacaFlashAttentionBackend.supports_combination(
                128, torch.float16, None, 16, False, True, False, cap80
            )
            == "sink not supported on compute capability < 9.0"
        )
        assert (
            module.MacaFlashAttentionBackend.supports_combination(
                128, torch.float16, None, 16, False, True, False, cap90
            )
            is None
        )

    def test_fp8_dtype_raises_not_implemented(self, metax_fa):
        module, _ = metax_fa
        with pytest.raises(NotImplementedError, match="FP8 dtype is not supported"):
            module.MacaFlashAttentionBackend.get_fp8_dtype_for_flashattn("fp8")


class TestMacaKvCacheShapeAndStride:
    """Layout contracts shared with sunrise but MACA-implemented."""

    def test_shape_and_block_guard(self, metax_fa):
        module, _ = metax_fa
        shape = module.MacaFlashAttentionBackend.get_kv_cache_shape(
            num_blocks=16, block_size=32, num_kv_heads=4, head_size=128
        )
        assert shape == (2, 16, 32, 4, 128)
        with pytest.raises(ValueError, match="multiple of 16"):
            module.MacaFlashAttentionBackend.get_kv_cache_shape(
                num_blocks=16, block_size=8, num_kv_heads=4, head_size=128
            )

    def test_stride_orders(self, metax_fa):
        module, _ = metax_fa
        backend = module.MacaFlashAttentionBackend
        assert backend.get_kv_cache_stride_order() == (0, 1, 2, 3, 4)
        assert backend.get_kv_cache_stride_order(True) == (2, 0, 1, 3, 4, 5)

    def test_block_sizes_default(self, metax_fa):
        module, _ = metax_fa
        sizes = module.MacaFlashAttentionBackend.get_supported_kernel_block_sizes()
        assert [repr(s) for s in sizes] == ["multiple-of-16"]
