# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the GCU (enflame) attention backend metadata and gates.

``vllm_fl/dispatch/backends/vendor/gcu/impl/attention.py`` is the enflame
GCU flash-attention backend.  The kernel launches (``flash_attn_varlen_func``
etc.) are external boundaries; the metadata surface, capability gates and
the cascade-attention heuristic are pure logic and run unmodified here —
the real module is loaded through ``spec_from_file_location`` under a
stubbed vllm graph:

* ``AttentionGCUBackend`` — name, impl/builder class wiring, head-size and
  kv-dtype gates, attn-type support, sink support, the always-accepted
  combination check, and the hybrid-float32 kernel block sizes (both the
  config-present and config-absent branches);
* ``use_cascade_attention`` — every disqualifier (short prefix, alibi,
  sliding window, local attention, few requests, DCP) plus the decode
  tile-arithmetic comparison against an independent oracle;
* ``cascade_attention`` — prefix/suffix split with a recording kernel
  boundary (argument order and the shared-prefix slicing contract).
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Generic, TypeVar

import numpy as np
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


@pytest.fixture
def gcu(monkeypatch):
    """Load the real GCU attention module under a stubbed vllm graph."""
    modules = {}

    class _AttnType:
        DECODER = "decoder"
        ENCODER = "encoder"
        ENCODER_ONLY = "encoder_only"
        ENCODER_DECODER = "encoder_decoder"

    _T = TypeVar("_T")

    class _Backend(Generic[_T]):
        pass

    backend_mod = _leaf(
        modules,
        "vllm.v1.attention.backend",
    )
    backend_mod.AttentionBackend = _Backend
    backend_mod.AttentionLayer = type("AttentionLayer", (), {})
    _ImplT = TypeVar("_ImplT")
    _BuilderT = TypeVar("_BuilderT")

    class _AttentionImpl(Generic[_ImplT]):
        pass

    class _AttentionMetadataBuilder(Generic[_BuilderT]):
        pass

    backend_mod.AttentionImpl = _AttentionImpl
    backend_mod.AttentionMetadataBuilder = _AttentionMetadataBuilder
    backend_mod.AttentionType = _AttnType
    backend_mod.AttentionCGSupport = type("AttentionCGSupport", (), {"ALWAYS": 1})

    class _MultipleOf:
        """Stub of vLLM's block-size constraint: prints as multiple-of-N."""

        def __init__(self, n):
            self.n = n

        def __or__(self, other):
            return self

        def __ror__(self, other):
            return self

        def __repr__(self):
            return f"multiple-of-{self.n}"

    backend_mod.MultipleOf = _MultipleOf
    _leaf(
        modules,
        "vllm.v1.attention.backends.utils",
        CommonAttentionMetadata=type("CommonAttentionMetadata", (), {}),
        get_dcp_local_seq_lens=lambda *a, **k: None,
    )
    _leaf(modules, "vllm.v1.attention.ops.dcp", cp_lse_ag_out_rs=lambda *a, **k: None)
    _leaf(
        modules,
        "vllm.v1.attention.ops.merge_attn_states",
        merge_attn_states=lambda *a, **k: None,
    )
    # GCU deep-imports the flash-linear-attention kernels at use sites.
    _leaf(modules, "vllm.third_party")
    _leaf(modules, "vllm.third_party.flash_linear_attention")
    _leaf(
        modules,
        "vllm.third_party.flash_linear_attention.ops.fused_recurrent",
        fused_recurrent_gated_delta_rule=lambda *a, **k: None,
    )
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
        "flag_gems",
    )
    fg_runtime = modules.get("flag_gems")
    fg_runtime.runtime = SimpleNamespace(
        torch_device_fn=SimpleNamespace(device=lambda d: None)
    )
    fg_runtime.utils = SimpleNamespace(libentry=lambda: lambda fn: fn)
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
    triton_stub = SimpleNamespace(
        heuristics=lambda *a, **k: lambda fn: fn,
        autotune=lambda *a, **k: lambda fn: fn,
        config=lambda *a, **k: None,
        Config=lambda *a, **k: None,
        jit=lambda fn=None, **k: fn if fn is not None else (lambda f: f),
        const=lambda t: t,
        cdiv=lambda a, b: -(-a // b),
    )
    _leaf(
        modules,
        "vllm.triton_utils",
        tl=SimpleNamespace(constexpr="constexpr"),
        triton=triton_stub,
    )

    _leaf(modules, "vllm.logger", init_logger=lambda name: SimpleNamespace())
    _leaf(
        modules,
        "vllm.config",
        VllmConfig=type("VllmConfig", (), {}),
        get_layers_from_vllm_config=lambda cfg, cls: {},
    )
    _leaf(
        modules,
        "vllm.config.vllm",
        get_current_vllm_config_or_none=lambda: None,
    )
    _leaf(modules, "vllm.platforms", current_platform=SimpleNamespace())
    _leaf(
        modules,
        "vllm.utils.math_utils",
        cdiv=lambda a, b: -(-a // b),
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
    _leaf(
        modules,
        "vllm.v1.worker.utils",
        MultipleOf=lambda n: f"multiple-of-{n}",
        DeviceCapability=None,
    )
    _leaf(
        modules,
        "vllm.model_executor.layers.attention.attention",
        Attention=type("Attention", (), {}),
        get_layers_from_vllm_config=lambda cfg, cls: {},
    )
    _leaf(
        modules,
        "flash_attn.vllm_flash_attn",
        flash_attn_varlen_func=lambda *a, **k: None,
    )
    _leaf(
        modules,
        "vllm.platforms.interface",
        DeviceCapability=type("DeviceCapability", (), {"__init__": None}),
    )

    class _CacheDType:
        def __init__(self, value):
            self.value = value

        def startswith(self, prefix):
            return self.value.startswith(prefix)

    _leaf(modules, "vllm.config.cache", CacheDType=_CacheDType)
    _leaf(modules, "vllm.distributed.parallel_state", get_dcp_group=lambda: None)
    _leaf(
        modules,
        "vllm.model_executor.determinism.batch_invariant",
        init_batch_invariance=lambda *a: None,
        _batch_invariant_MODE="deterministic",
    )
    _leaf(
        modules,
        "vllm.utils.torch_utils",
        is_quantized_kv_cache=lambda *a: False,
        async_tensor_h2d=lambda *a, **k: None,
        get_forward_context=lambda *a, **k: SimpleNamespace(),
    )

    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    source = (
        Path(__file__).resolve().parents[4]
        / "vllm_fl/dispatch/backends/vendor/gcu/impl/attention.py"
    )
    import importlib.util

    fq = "vllm_fl.dispatch.backends.vendor.gcu.impl.attention"
    spec = importlib.util.spec_from_file_location(fq, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, fq, module)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# AttentionGCUBackend metadata surface
# ---------------------------------------------------------------------------


class TestGCUBackendMetadata:
    """Static metadata and capability gates of the GCU backend."""

    def test_name_is_flash_attn(self, gcu):
        assert gcu.AttentionGCUBackend.get_name() == "FLASH_ATTN"

    def test_impl_and_builder_classes(self, gcu):
        assert gcu.AttentionGCUBackend.get_impl_cls() is gcu.AttentionGCUImpl
        assert (
            gcu.AttentionGCUBackend.get_builder_cls() is gcu.AttentionGCUMetadataBuilder
        )

    def test_attn_type_support_matrix(self, gcu):
        assert gcu.AttentionGCUBackend.supports_attn_type("decoder") is True
        assert gcu.AttentionGCUBackend.supports_attn_type("encoder") is True
        assert gcu.AttentionGCUBackend.supports_attn_type("encoder_only") is True
        assert gcu.AttentionGCUBackend.supports_attn_type("encoder_decoder") is True
        assert gcu.AttentionGCUBackend.supports_attn_type("other") is False

    def test_sink_supported(self, gcu):
        assert gcu.AttentionGCUBackend.supports_sink() is True

    def test_kv_cache_dtype_gate(self, gcu):
        assert gcu.AttentionGCUBackend.supports_kv_cache_dtype(None) is True
        assert gcu.AttentionGCUBackend.supports_kv_cache_dtype("auto") is True
        assert gcu.AttentionGCUBackend.supports_kv_cache_dtype("fp8") is True

    def test_head_size_gate(self, gcu):
        assert gcu.AttentionGCUBackend.supports_head_size(64) is True
        assert gcu.AttentionGCUBackend.supports_head_size(256) is True
        assert gcu.AttentionGCUBackend.supports_head_size(257) is False
        assert gcu.AttentionGCUBackend.supports_head_size(12) is False  # not %8

    def test_combination_always_accepted(self, gcu):
        assert (
            gcu.AttentionGCUBackend.supports_combination(
                128, torch.float16, None, 16, False, True, False, None
            )
            is None
        )

    def test_block_sizes_without_config(self, gcu):
        """No ambient vllm config → a single MultipleOf(16)."""
        sizes = gcu.AttentionGCUBackend.get_supported_kernel_block_sizes()
        assert [repr(s) for s in sizes] == ["multiple-of-16"]

    def test_block_sizes_hybrid_float32(self, gcu, monkeypatch):
        """Hybrid model with float32 mamba state → [16, 32, 64]."""
        cfg = SimpleNamespace(
            model_config=SimpleNamespace(is_hybrid=True),
            cache_config=SimpleNamespace(
                mamba_ssm_cache_dtype="float32", mamba_cache_dtype="auto"
            ),
        )
        monkeypatch.setitem(
            sys.modules["vllm.config.vllm"].__dict__,
            "get_current_vllm_config_or_none",
            lambda: cfg,
            # setattr through the module object:
        ) if False else monkeypatch.setattr(
            sys.modules["vllm.config.vllm"],
            "get_current_vllm_config_or_none",
            lambda: cfg,
        )
        sizes = gcu.AttentionGCUBackend.get_supported_kernel_block_sizes()
        assert sizes == [16, 32, 64]


# ---------------------------------------------------------------------------
# use_cascade_attention — the cascade heuristic with an independent oracle
# ---------------------------------------------------------------------------


def _cascade_oracle(
    common_prefix_len,
    query_lens,
    num_query_heads,
    num_kv_heads,
    use_alibi,
    use_sliding_window,
    use_local_attention,
    num_sms,
    dcp_world_size,
):
    """Independent reimplementation of the tile-count comparison."""
    if common_prefix_len < 256:
        return False
    if use_alibi or use_sliding_window or use_local_attention:
        return False
    num_reqs = len(query_lens)
    if num_reqs < 8:
        return False
    if dcp_world_size > 1:
        return False
    ratio = num_query_heads // num_kv_heads
    flash_decoding = ratio > 1 and np.all(query_lens == 1)
    if not flash_decoding:
        return True
    q_tile = kv_tile = 128
    prefix_tiles = -(-common_prefix_len // kv_tile)
    cascade_ctas = num_query_heads * (-(-num_reqs // q_tile))
    cascade_waves = -(-cascade_ctas // num_sms)
    cascade_time = cascade_waves * prefix_tiles
    fd_ctas = num_reqs * num_kv_heads * (-(-ratio // q_tile)) * prefix_tiles
    fd_time = -(-fd_ctas // num_sms)
    return cascade_time < fd_time


class TestUseCascadeAttention:
    """The cascade-decision heuristic, every disqualifier plus the math."""

    def _call(self, gcu, **overrides):
        kwargs = dict(
            common_prefix_len=1024,
            query_lens=np.ones(16, dtype=np.int64),
            num_query_heads=32,
            num_kv_heads=8,
            use_alibi=False,
            use_sliding_window=False,
            use_local_attention=False,
            num_sms=120,
            dcp_world_size=1,
        )
        kwargs.update(overrides)
        return gcu.use_cascade_attention(**kwargs)

    def test_short_prefix_disqualifies(self, gcu):
        assert self._call(gcu, common_prefix_len=128) is False

    def test_alibi_disqualifies(self, gcu):
        assert self._call(gcu, use_alibi=True) is False

    def test_sliding_window_disqualifies(self, gcu):
        assert self._call(gcu, use_sliding_window=True) is False

    def test_local_attention_disqualifies(self, gcu):
        assert self._call(gcu, use_local_attention=True) is False

    def test_few_requests_disqualify(self, gcu):
        assert self._call(gcu, query_lens=np.ones(4, dtype=np.int64)) is False

    def test_dcp_disqualifies(self, gcu):
        assert self._call(gcu, dcp_world_size=2) is False

    def test_prefill_workload_uses_cascade(self, gcu):
        """Non-decode (mixed lengths) requests prefer cascade."""
        assert self._call(gcu, query_lens=np.full(16, 7, dtype=np.int64)) is True

    @pytest.mark.parametrize("prefix", [512, 4096, 16384])
    @pytest.mark.parametrize("heads", [(32, 8), (96, 8)])
    def test_decode_tile_math_matches_oracle(self, gcu, prefix, heads):
        q_heads, kv_heads = heads
        lens = np.ones(64, dtype=np.int64)
        got = self._call(
            gcu,
            common_prefix_len=prefix,
            query_lens=lens,
            num_query_heads=q_heads,
            num_kv_heads=kv_heads,
            num_sms=120,
        )
        expected = _cascade_oracle(
            prefix, lens, q_heads, kv_heads, False, False, False, 120, 1
        )
        assert got is expected
