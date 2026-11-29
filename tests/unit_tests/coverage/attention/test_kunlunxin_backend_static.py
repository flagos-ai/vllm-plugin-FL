# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the kunlunxin attention backend static surface.

``vllm_fl/dispatch/backends/vendor/kunlunxin/impl/attention.py`` guards
its real kernels behind ``xtorch_ops`` (absent on CPU). The static
metadata, spec customization and KV-cache split helpers are pure logic
and run unmodified via ``spec_from_file_location`` under a stubbed vllm
graph:

* ``KunlunxinAttentionBackend`` — CUSTOM name, class wiring, head sizes,
  the legacy (2, blocks, heads, block, head) kv shape, equal-K/V-head
  spec customization with its ValueError, and the two layouts;
* ``is_kunlunxin_ops_available`` — False on hosts without xtorch_ops;
* ``KunlunxinPagedAttention.split_kv_cache`` — dim-1 vs dim-0 unbind and
  the reshaped planes;
* ``physical_block_stride`` — whole-page stride with the padded-stride
  ValueError;
* ``KunlunxinMetadata`` — post_init bias slots default to None and the
  encoder/cross attention metadata completeness properties.
"""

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


@pytest.fixture
def klx(monkeypatch):
    """Load the real kunlunxin attention module under a stubbed vllm graph.

    xtorch_ops is deliberately NOT installed, so the module's own
    availability gate exercises its ImportError branch.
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
    backend_mod.AttentionLayer = type("AttentionLayer", (), {})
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
        num_head_slots: int = 1
        state_content_bytes: int = 0

    _leaf(
        modules,
        "vllm.v1.kv_cache_interface",
        AttentionSpec=_Spec,
        MambaSpec=type("MambaSpec", (), {}),
        UniformTypeKVCacheSpecs=type("UniformTypeKVCacheSpecs", (), {}),
    )

    class _Layout:
        LHBNC = "LHBNC"
        LBHNC = "LBHNC"
        BHNC = "BHNC"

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

    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    source = (
        Path(__file__).resolve().parents[4]
        / "vllm_fl/dispatch/backends/vendor/kunlunxin/impl/attention.py"
    )
    import importlib.util

    fq = "vllm_fl.dispatch.backends.vendor.kunlunxin.impl.attention"
    spec = importlib.util.spec_from_file_location(fq, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, fq, module)
    spec.loader.exec_module(module)
    return module


class TestKunlunxinBackendStatic:
    """Backend metadata and static contracts."""

    def test_name_is_custom(self, klx):
        assert klx.KunlunxinAttentionBackend.get_name() == "CUSTOM"

    def test_class_wiring(self, klx):
        assert (
            klx.KunlunxinAttentionBackend.get_impl_cls()
            is klx.KunlunxinAttentionBackendImpl
        )
        assert klx.KunlunxinAttentionBackend.get_metadata_cls() is klx.KunlunxinMetadata
        assert (
            klx.KunlunxinAttentionBackend.get_builder_cls()
            is klx.KunlunxinAttentionMetadataBuilder
        )

    def test_supported_head_sizes(self, klx):
        assert klx.KunlunxinAttentionBackend.get_supported_head_sizes() == [
            32,
            64,
            80,
            96,
            112,
            120,
            128,
            192,
            256,
        ]

    def test_legacy_kv_shape(self, klx):
        shape = klx.KunlunxinAttentionBackend.get_kv_cache_shape(
            num_blocks=64, block_size=16, num_kv_heads=4, head_size=128
        )
        assert shape == (2, 64, 4, 16, 128)

    def test_supported_layouts(self, klx):
        from vllm.v1.kv_cache_layout import KVCacheLayout

        assert klx.KunlunxinAttentionBackend.supported_kv_cache_layouts() == (
            KVCacheLayout.LHBNC,
            KVCacheLayout.LBHNC,
        )

    def test_ops_unavailable_without_xtorch(self, klx):
        """On hosts without xtorch_ops the availability gate is False."""
        assert klx.is_kunlunxin_ops_available() is False


class TestCustomizeSpec:
    """The dense-HND spec customization."""

    def _spec(self, head_size=64, head_size_v=64, heads=4, dtype=torch.bfloat16):
        from vllm.v1.kv_cache_interface import AttentionSpec

        return AttentionSpec(
            head_size=head_size,
            head_size_v=head_size_v,
            num_kv_heads=heads,
            dtype=dtype,
        )

    def test_equal_head_sizes_customized(self, klx):
        spec = self._spec()
        customized = klx.KunlunxinAttentionBackend.customize_spec(spec)
        assert customized is not spec
        assert customized.num_head_slots == 2
        # state_content_bytes = heads * head_size * dtype_size (2 for bf16)
        assert customized.state_content_bytes == 4 * 64 * 2

    def test_unequal_head_sizes_rejected(self, klx):
        spec = self._spec(head_size=64, head_size_v=32)
        with pytest.raises(ValueError, match="equal K/V head sizes"):
            klx.KunlunxinAttentionBackend.customize_spec(spec)


class TestPagedAttentionHelpers:
    """KV-cache plane split and stride arithmetic."""

    def test_split_kv_cache_4d_unbinds_dim1(self, klx):
        """A 4D [B, 2, N, C] tensor unbinds K/V on dim 1 and re-views pages.

        With heads=2 and head=8, each plane's N*C must equal 2*k*8; the
        oracle reads the same planes through plain indexing.
        """
        blocks, heads, head = 3, 2, 8
        tokens = heads * 2 * head  # per-plane token span re-viewed into pages
        cache = torch.arange(blocks * 2 * tokens * head).reshape(
            blocks, 2, tokens, head
        )
        key_cache, value_cache = klx.KunlunxinPagedAttention.split_kv_cache(
            cache, heads, head
        )
        # Production view: (blocks, heads, tokens_per_page, head) with the
        # per-plane block row re-spanned into pages.
        # The per-plane row (tokens*head elements per block) re-spans into
        # pages of (heads, k, head): k = tokens*head/(heads*head).
        pages_per_block = tokens * head // (heads * head)
        assert key_cache.shape == (blocks, heads, pages_per_block, head)
        assert torch.equal(
            key_cache, cache[:, 0].reshape(blocks, heads, pages_per_block, head)
        )
        assert torch.equal(
            value_cache, cache[:, 1].reshape(blocks, heads, pages_per_block, head)
        )

    def test_split_kv_cache_higher_dim_unbinds_dim0(self, klx):
        """A 5D [2, B, H, N, C] tensor unbinds K/V on dim 0."""
        blocks, heads, block, dim = 2, 2, 8, 16
        cache = torch.arange(2 * blocks * heads * block * dim).reshape(
            2, blocks, heads, block, dim
        )
        key_cache, value_cache = klx.KunlunxinPagedAttention.split_kv_cache(
            cache, heads, dim
        )
        assert torch.equal(key_cache, cache[0])
        assert torch.equal(value_cache, cache[1])

    def test_physical_block_stride(self, klx):
        """A contiguous plane has a stride of exactly one page per block."""
        plane = torch.zeros(4, 2, 8, 16)  # 4 blocks of 2*8*16 elements
        stride = klx.KunlunxinPagedAttention.physical_block_stride(plane)
        assert stride == 1

    def test_padded_stride_rejected(self, klx):
        """A plane whose block stride spans a fractional page count raises.

        A [4, 2, 8, 16] view with row stride 257 (page is 256 elements)
        leaves divmod padding 1 — not whole pages.
        """
        backing = torch.zeros(4 * 257 + 256)
        plane = backing.as_strided((4, 2, 8, 16), (257, 128, 16, 1))
        with pytest.raises(ValueError, match="not a whole number of pages"):
            klx.KunlunxinPagedAttention.physical_block_stride(plane)


class TestKunlunxinMetadataSlots:
    """post_init bias slots and the completeness properties."""

    def _metadata(self, klx, **overrides):
        kwargs = dict(
            seq_lens_tensor=None,
            max_decode_seq_len=0,
            block_tables=None,
            num_prefills=1,
            num_prefill_tokens=8,
            num_decode_tokens=0,
            slot_mapping=torch.zeros(8, dtype=torch.long),
            enable_kv_scales_calculation=False,
            max_prefill_seq_len=8,
        )
        kwargs.update(overrides)
        # Drop constructor args the dataclass does not declare.
        metadata = object.__new__(klx.KunlunxinMetadata)
        for key, value in kwargs.items():
            setattr(metadata, key, value)
        metadata.__post_init__()
        return metadata

    def test_post_init_bias_slots_default_none(self, klx):
        metadata = self._metadata(klx)
        assert metadata.attn_bias is None
        assert metadata.encoder_attn_bias is None
        assert metadata.cross_attn_bias is None

    def test_encoder_metadata_completeness(self, klx):
        metadata = self._metadata(klx)
        metadata.encoder_seq_lens = None
        metadata.encoder_seq_lens_tensor = None
        metadata.max_encoder_seq_len = None
        assert metadata.is_all_encoder_attn_metadata_set is False
        metadata.encoder_seq_lens = [4, 4]
        metadata.encoder_seq_lens_tensor = torch.tensor([4, 4])
        metadata.max_encoder_seq_len = 4
        assert metadata.is_all_encoder_attn_metadata_set is True

    def test_cross_metadata_requires_encoder_plus_own(self, klx):
        metadata = self._metadata(klx)
        metadata.encoder_seq_lens = [4]
        metadata.encoder_seq_lens_tensor = torch.tensor([4])
        metadata.max_encoder_seq_len = 4
        metadata.cross_slot_mapping = None
        metadata.cross_block_tables = None
        assert metadata.is_all_cross_attn_metadata_set is False
        metadata.cross_slot_mapping = torch.zeros(2, dtype=torch.long)
        metadata.cross_block_tables = torch.zeros((1, 1), dtype=torch.long)
        assert metadata.is_all_cross_attn_metadata_set is True
