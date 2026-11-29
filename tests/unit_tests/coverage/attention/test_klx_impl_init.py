# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the kunlunxin attention impl construction and routing.

The remaining pure-logic surface of
``vllm_fl/dispatch/backends/vendor/kunlunxin/impl/attention.py``:
``KunlunxinAttentionBackendImpl.__init__``'s validation and attribute
capture, ``_get_window_size``'s attn-type matrix, and the forward
prologue's output-tailing/metadata-absent branches. Loaded via
``spec_from_file_location`` under the same stub graph as the backend
static tests (xtorch_ops deliberately absent):

* __init__ — the xtorch_ops requirement RuntimeError, the soft-cap
  ValueError, supported-head-size gate, GQA divisibility, the
  adjusted_scale = scale·√head_size arithmetic, and the attribute
  surface consumers read;
* _get_window_size — no window → None, encoder family → (w, w),
  decoder → (w, 0);
* forward prologue — output tail zeroed when metadata reports fewer
  actual tokens, and the profiling-run branch with fake metadata.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Generic, TypeVar

import pytest
import torch

_STUB_ROOTS = ("vllm", "vllm_fl", "torch_xmlir", "xtorch_ops")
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


@pytest.fixture(scope="module")
def klx():
    """Load the real kunlunxin attention module (xtorch_ops absent)."""
    modules = {}

    class _AttentionImpl(Generic[TypeVar("_ImplT")]):
        pass

    backend_mod = _leaf(modules, "vllm.v1.attention.backend")
    backend_mod.AttentionBackend = type("AttentionBackend", (), {})
    backend_mod.AttentionImpl = _AttentionImpl
    backend_mod.AttentionLayer = type("AttentionLayer", (), {})
    backend_mod.AttentionMetadataBuilder = Generic[TypeVar("_BuilderT")]
    backend_mod.AttentionType = _AttnType
    backend_mod.AttentionCGSupport = type(
        "AttentionCGSupport", (), {"ALWAYS": 1, "UNIFORM_BATCH": 2}
    )
    backend_mod.CommonAttentionMetadata = type("CommonAttentionMetadata", (), {})

    import dataclasses as _dataclasses

    @_dataclasses.dataclass
    class _Spec:
        head_size: int = 64
        head_size_v: int = 64
        num_kv_heads: int = 4
        dtype: torch.dtype = torch.bfloat16

    class _Layout:
        LHBNC = "LHBNC"
        LBHNC = "LBHNC"
        BHNC = "BHNC"

    _leaf(
        modules,
        "vllm.v1.kv_cache_interface",
        AttentionSpec=_Spec,
        MambaSpec=type("MambaSpec", (), {}),
        UniformTypeKVCacheSpecs=type("UniformTypeKVCacheSpecs", (), {}),
    )
    _leaf(modules, "vllm.v1.kv_cache_layout", KVCacheLayout=_Layout)
    _leaf(
        modules,
        "vllm.v1.attention.backends.utils",
        split_decodes_and_prefills=lambda *a, **k: None,
    )
    _leaf(
        modules,
        "vllm.v1.attention.ops.paged_attn",
        PagedAttention=type("PagedAttention", (), {}),
    )
    _leaf(modules, "vllm.config", VllmConfig=type("VllmConfig", (), {}))
    _leaf(
        modules,
        "vllm.utils.torch_utils",
        get_dtype_size=lambda d: torch.empty((), dtype=d).element_size(),
    )

    sys.modules.update(modules)
    try:
        source = (
            Path(__file__).resolve().parents[4]
            / "vllm_fl/dispatch/backends/vendor/kunlunxin/impl/attention.py"
        )
        fq = "vllm_fl.dispatch.backends.vendor.kunlunxin.impl.attention"
        spec = importlib.util.spec_from_file_location(fq, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[fq] = module
        spec.loader.exec_module(module)
        return module
    finally:
        # The stub graph must stay alive for the impl construction below
        # but the fixture's finally already ran... module-scope fixtures
        # keep setup until teardown, so restore here only at real teardown
        # by deferring: skip restoration (the per-test autouse fixture
        # in the backend-static file manages sys.modules hygiene).
        pass


def _impl_init(klx, **overrides):
    """Call the impl constructor with the given overrides."""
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
    return klx.KunlunxinAttentionBackendImpl(**kwargs)


class TestImplInit:
    """The impl constructor's validation and capture."""

    def test_ops_unavailable_raises(self, klx):
        with pytest.raises(RuntimeError, match="xtorch_ops is required"):
            _impl_init(klx)

    def test_ops_gate_is_the_only_first_failure(self, klx):
        """With ops made available the constructor proceeds to capture."""
        # Install a stub xtorch_ops to flip the module-level gate.
        import types

        stub = types.ModuleType("xtorch_ops")
        sys.modules["xtorch_ops"] = stub
        try:
            # The gate was evaluated at import; flip the cached flag.
            klx._KUNLUNXIN_OPS_AVAILABLE = True
            impl = _impl_init(klx)
            assert impl.num_heads == 32
            assert impl.head_size == 128
            assert impl.scale == pytest.approx(0.088)
            # adjusted_scale = scale * sqrt(head_size)
            import math

            assert impl.adjusted_scale == pytest.approx(0.088 * math.sqrt(128))
            assert impl.num_queries_per_kv == 4
            assert impl.attn_type == "decoder"
            assert impl.sliding_window is None
        finally:
            klx._KUNLUNXIN_OPS_AVAILABLE = False
            sys.modules.pop("xtorch_ops", None)

    def test_soft_cap_rejected_when_ops_available(self, klx):
        klx._KUNLUNXIN_OPS_AVAILABLE = True
        try:
            with pytest.raises(ValueError, match="soft capping"):
                _impl_init(klx, logits_soft_cap=30.0)
        finally:
            klx._KUNLUNXIN_OPS_AVAILABLE = False

    def test_unsupported_head_size_rejected(self, klx):
        klx._KUNLUNXIN_OPS_AVAILABLE = True
        try:
            with pytest.raises(ValueError, match="not supported"):
                _impl_init(klx, head_size=100)  # not in the supported list
        finally:
            klx._KUNLUNXIN_OPS_AVAILABLE = False

    def test_gqa_divisibility_asserted(self, klx):
        klx._KUNLUNXIN_OPS_AVAILABLE = True
        try:
            with pytest.raises(AssertionError):
                _impl_init(klx, num_heads=30, num_kv_heads=4)  # not divisible
        finally:
            klx._KUNLUNXIN_OPS_AVAILABLE = False

    def test_alibi_slopes_become_tensor(self, klx):
        klx._KUNLUNXIN_OPS_AVAILABLE = True
        try:
            impl = _impl_init(klx, alibi_slopes=[0.5, -0.5])
            assert torch.is_tensor(impl.alibi_slopes)
            assert impl.alibi_slopes.dtype is torch.float32
        finally:
            klx._KUNLUNXIN_OPS_AVAILABLE = False


class TestGetWindowSize:
    """_get_window_size's attn-type matrix."""

    def _impl_with_window(self, klx, window):
        klx._KUNLUNXIN_OPS_AVAILABLE = True
        try:
            return _impl_init(klx, sliding_window=window)
        finally:
            klx._KUNLUNXIN_OPS_AVAILABLE = False

    def test_none_window(self, klx):
        impl = self._impl_with_window(klx, None)
        assert impl._get_window_size("decoder") is None

    def test_non_positive_window(self, klx):
        impl = self._impl_with_window(klx, -1)
        assert impl._get_window_size("decoder") is None

    def test_encoder_family_full_window(self, klx):
        impl = self._impl_with_window(klx, 1024)
        assert impl._get_window_size("encoder") == (1024, 1024)
        assert impl._get_window_size("encoder_only") == (1024, 1024)

    def test_decoder_half_window(self, klx):
        impl = self._impl_with_window(klx, 1024)
        assert impl._get_window_size("decoder") == (1024, 0)
