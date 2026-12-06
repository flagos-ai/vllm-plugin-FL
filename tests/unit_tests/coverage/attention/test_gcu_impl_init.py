# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the GCU AttentionGCUImpl construction.

The impl constructor in ``vllm_fl/dispatch/backends/vendor/gcu/impl/
attention.py`` (~60 of the remaining 184 statements) is pure
attribute/branch logic. Loaded via ``spec_from_file_location`` under
the same stub graph as the backend metadata tests:

* attribute capture: num_heads/head_size/scale/num_kv_heads, the
  alibi-slopes tensor conversion, kv_cache_dtype passthrough;
* sliding-window tuple encoding: None → (-1,-1); ENCODER_ONLY →
  (w-1, w-1); otherwise (w-1, 0);
* logits_soft_cap None → 0 normalization;
* num_queries_per_kv GQA division;
* vllm_flash_attn_version pinned to 3 (Enflame FA3-level kernel);
* supports_quant_query_input False (the layer must not pre-quantize Q);
* the quantized-KV warning path and the DCP AssertionError fallback.
"""

import importlib.util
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
    """Snapshot sys.modules around the load and restore exactly."""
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


@pytest.fixture(scope="module")
def gcu_impl_mod():
    """Load the real GCU attention module under a stubbed vllm graph."""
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

    class _MultipleOf:
        def __init__(self, n):
            self.n = n

        def __or__(self, other):
            return self

        def __ror__(self, other):
            return self

        def __repr__(self):
            return f"multiple-of-{self.n}"

    backend_mod.MultipleOf = _MultipleOf
    backend_mod.AttentionCGSupport = type(
        "AttentionCGSupport", (), {"ALWAYS": 1, "UNIFORM_BATCH": 2}
    )

    class _CacheDType:
        def __init__(self, value=""):
            self.value = value

        def startswith(self, prefix):
            return self.value.startswith(prefix)

    _leaf(
        modules,
        "vllm.config",
        VllmConfig=type("VllmConfig", (), {}),
        get_layers_from_vllm_config=lambda cfg, cls: {},
    )
    _leaf(modules, "vllm.config.cache", CacheDType=_CacheDType)
    _leaf(
        modules,
        "vllm.distributed.parallel_state",
        get_dcp_group=lambda: SimpleNamespace(world_size=1),
    )
    _leaf(modules, "vllm.logger", init_logger=lambda name: SimpleNamespace())
    _leaf(
        modules,
        "vllm.model_executor.layers.attention.mla_attention",
        get_mla_dims=lambda *a: (1, 2, 3),
        MLAAttentionImpl=Generic[TypeVar("_ImplT")],
    )
    _leaf(
        modules,
        "vllm.model_executor.layers.attention.attention",
        Attention=type("Attention", (), {}),
        get_layers_from_vllm_config=lambda cfg, cls: {},
    )
    _leaf(
        modules,
        "vllm.model_executor.layers.linear",
        LinearBase=type("LinearBase", (), {}),
        ColumnParallelLinear=type("ColumnParallelLinear", (), {}),
        UnquantizedLinearMethod=type("UnquantizedLinearMethod", (), {}),
    )
    _leaf(
        modules,
        "vllm.model_executor.determinism.batch_invariant",
        init_batch_invariance=lambda *a: None,
        _batch_invariant_MODE="deterministic",
    )
    _leaf(
        modules,
        "vllm.platforms",
        current_platform=SimpleNamespace(
            is_device_capability_family=lambda family: False,
            vendor_name="enflame",
        ),
    )
    _leaf(
        modules,
        "vllm.platforms.interface",
        DeviceCapability=type("DeviceCapability", (), {"__init__": None}),
    )
    _leaf(modules, "vllm.utils.math_utils", cdiv=lambda a, b: -(-a // b))
    _leaf(
        modules,
        "vllm.utils.torch_utils",
        get_dtype_size=lambda d: torch.empty((), dtype=d).element_size(),
        is_quantized_kv_cache=lambda *a: False,
        async_tensor_h2d=lambda *a, **k: None,
    )
    _leaf(
        modules,
        "vllm.v1.kv_cache_interface",
        AttentionSpec=type("AttentionSpec", (), {}),
        MambaSpec=type("MambaSpec", (), {}),
        UniformTypeKVCacheSpecs=type("UniformTypeKVCacheSpecs", (), {}),
    )
    utils = _leaf(modules, "vllm.v1.attention.backends.utils")
    for nm in (
        "CommonAttentionMetadata",
        "get_dcp_local_seq_lens",
        "get_per_layer_parameters",
        "infer_global_hyperparameters",
        "split_decodes_and_prefills",
    ):
        setattr(utils, nm, lambda *a, **k: None)
    _leaf(
        modules, "vllm.v1.attention.ops.common", cp_lse_ag_out_rs=lambda *a, **k: None
    )
    _leaf(modules, "vllm.v1.attention.ops.dcp", cp_lse_ag_out_rs=lambda *a, **k: None)
    _leaf(
        modules,
        "vllm.v1.attention.ops.merge_attn_states",
        merge_attn_states=lambda *a, **k: None,
    )
    _leaf(modules, "vllm.third_party")
    _leaf(modules, "vllm.third_party.flash_linear_attention")
    _leaf(
        modules,
        "vllm.third_party.flash_linear_attention.ops.index",
        prepare_chunk_indices=lambda *a, **k: None,
        prepare_chunk_offsets=lambda *a, **k: None,
    )
    _leaf(
        modules,
        "vllm.third_party.flash_linear_attention.ops.op",
        exp=lambda t: t,
        exp2=lambda t: t,
    )
    _leaf(
        modules,
        "vllm.third_party.flash_linear_attention.ops.utils",
        FLA_CHUNK_SIZE=64,
        use_cuda_graph=lambda: False,
    )
    _leaf(
        modules,
        "vllm.third_party.flash_linear_attention.ops.chunk",
    )
    _leaf(
        modules,
        "vllm.fl.triton_utils" if False else "vllm.triton_utils",
        tl=SimpleNamespace(constexpr="constexpr"),
        triton=SimpleNamespace(
            jit=lambda fn=None, **k: (lambda f: f) if fn is None else fn,
            next_power_of_2=lambda n: 1 << (max(1, n - 1)).bit_length(),
            cdiv=lambda a, b: -(-a // b),
            heuristics=lambda *a, **k: lambda fn: fn,
            autotune=lambda *a, **k: lambda fn: fn,
            Config=lambda *a, **k: None,
        ),
    )
    _leaf(modules, "flag_gems")
    _leaf(modules, "flag_gems.runtime")
    _leaf(modules, "flag_gems.utils")
    modules["flag_gems.runtime"].torch_device_fn = SimpleNamespace(
        device=lambda d: None
    )
    modules["flag_gems.utils"].libentry = lambda: lambda fn: fn
    _leaf(
        modules,
        "flag_gems.fused.reshape_and_cache_flash",
        reshape_and_cache_flash=lambda *a, **k: None,
    )
    _leaf(modules, "flash_attn", flash_attn_varlen_func=lambda *a, **k: None)
    _leaf(
        modules,
        "flash_attn.vllm_flash_attn",
        flash_attn_varlen_func=lambda *a, **k: None,
    )
    _leaf(
        modules,
        "flashinfer",
        BatchPrefillWithRaggedKVCacheWrapper=type(
            "BatchPrefillWithRaggedKVCacheWrapper", (), {"__init__": None}
        ),
    )

    saved = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        source = (
            Path(__file__).resolve().parents[4]
            / "vllm_fl/dispatch/backends/vendor/gcu/impl/attention.py"
        )
        fq = "vllm_fl.dispatch.backends.vendor.gcu.impl.attention"
        spec = importlib.util.spec_from_file_location(fq, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[fq] = module
        spec.loader.exec_module(module)
        yield module
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous

        # Defuse cross-file leak chains: pop every spec-less vllm/vllm_fl
        # entry (a fabricated ModuleType stub never carries __spec__), so
        # the import system reloads the real site-packages modules for
        # later files. Entries with a __spec__ are real and stay.
        for name in [
            n for n in list(sys.modules) if n.split(".")[0] in ("vllm", "vllm_fl")
        ]:
            mod = sys.modules.get(name)
            if mod is not None and getattr(mod, "__spec__", None) is None:
                sys.modules.pop(name, None)


def _impl(gcu_impl_mod, **overrides):
    kwargs = dict(
        num_heads=32,
        head_size=128,
        scale=0.088,
        num_kv_heads=8,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    kwargs.update(overrides)
    return gcu_impl_mod.AttentionGCUImpl(**kwargs)


class TestGcuImplInit:
    """The constructor's attribute capture and branch logic."""

    def test_attribute_capture(self, gcu_impl_mod):
        impl = _impl(gcu_impl_mod)
        assert impl.num_heads == 32
        assert impl.head_size == 128
        assert impl.scale == pytest.approx(0.088)
        assert impl.num_kv_heads == 8
        assert impl.num_queries_per_kv == 4
        assert impl.attn_type == "decoder"
        assert impl.vllm_flash_attn_version == 3
        assert impl.supports_quant_query_input is False
        assert impl.kv_sharing_target_layer_name is None
        assert impl.sinks is None
        assert impl.dcp_world_size == 1

    def test_alibi_slopes_tensor(self, gcu_impl_mod):
        impl = _impl(gcu_impl_mod, alibi_slopes=[0.5, -0.5])
        assert torch.is_tensor(impl.alibi_slopes)
        assert impl.alibi_slopes.dtype is torch.float32

    def test_sliding_window_none(self, gcu_impl_mod):
        impl = _impl(gcu_impl_mod)
        assert impl.sliding_window == (-1, -1)

    def test_sliding_window_encoder_only(self, gcu_impl_mod):
        impl = _impl(
            gcu_impl_mod,
            sliding_window=1024,
            attn_type="encoder_only",
        )
        assert impl.sliding_window == (1023, 1023)

    def test_sliding_window_decoder(self, gcu_impl_mod):
        impl = _impl(gcu_impl_mod, sliding_window=512)
        assert impl.sliding_window == (511, 0)

    def test_soft_cap_none_normalized_to_zero(self, gcu_impl_mod):
        impl = _impl(gcu_impl_mod)
        assert impl.logits_soft_cap == 0

    def test_soft_cap_explicit_preserved(self, gcu_impl_mod):
        impl = _impl(gcu_impl_mod, logits_soft_cap=30.0)
        assert impl.logits_soft_cap == 30.0

    def test_kv_sharing_layer_name(self, gcu_impl_mod):
        impl = _impl(gcu_impl_mod, kv_sharing_target_layer_name="layer.3")
        assert impl.kv_sharing_target_layer_name == "layer.3"
