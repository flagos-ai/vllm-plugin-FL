# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for vllm_fl.kv_cache.ascend.hybrid logic not covered elsewhere.

``hybrid.py`` implements dense Ascend hybrid cache views over shared byte
pools.  The module imports vllm at module level, so the stub vllm graph
below only mocks the external vllm boundary (interface dataclasses and
helpers); every function under test runs unmodified on plain CPU tensors.
Numeric expectations are computed with independent arithmetic in the tests
(byte offsets, page paddings, copy/zero semantics spelled out by hand).
"""

import math
import sys
import types
from dataclasses import dataclass, replace

import pytest
import torch


def _install_vllm_stubs():
    """Minimal vllm module graph hybrid.py imports at module level."""
    vllm = types.ModuleType("vllm")
    vllm.__path__ = []
    models = types.ModuleType("vllm.model_executor.models")
    models.__path__ = []
    models.ModelRegistry = types.SimpleNamespace(
        resolve_model_cls=lambda *a, **k: (None, None)
    )
    math_utils = types.ModuleType("vllm.utils.math_utils")
    math_utils.cdiv = lambda a, b: -(-a // b)
    torch_utils = types.ModuleType("vllm.utils.torch_utils")

    def get_dtype_size(dtype):
        """Independent dtype-size oracle (matches torch's element_size)."""
        return torch.empty((), dtype=dtype).element_size()

    torch_utils.STR_DTYPE_TO_TORCH_DTYPE = {
        "auto": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    torch_utils.get_dtype_size = get_dtype_size
    utils = types.ModuleType("vllm.utils")
    utils.__path__ = []
    utils.math_utils = math_utils
    utils.torch_utils = torch_utils
    iface = types.ModuleType("vllm.v1.kv_cache_interface")
    iface.__path__ = []

    @dataclass
    class AttentionSpec:
        """Stub of the vllm interface class used for isinstance dispatch."""

        block_size: int = 16
        num_kv_heads: int = 2
        head_size: int = 8
        head_size_v: int = 8
        page_size_bytes: int = 256
        dtype: object = torch.float32
        tokens_per_state: int = 1
        page_size_padded: int | None = None

    @dataclass
    class FullAttentionSpec(AttentionSpec):
        num_head_slots: int | None = None
        kv_quant_mode: int = 0

        @property
        def num_heads(self):
            return self.num_head_slots or self.num_kv_heads

    @dataclass
    class MLAAttentionSpec(FullAttentionSpec):
        head_size_v: int = 0
        cache_role: str = "sparse"
        model_version: str | None = None

    iface.FullAttentionSpec = FullAttentionSpec
    iface.MLAAttentionSpec = MLAAttentionSpec
    iface.SparseCacheRole = types.SimpleNamespace(INDEXER="indexer")
    iface.KVQuantMode = types.SimpleNamespace(NONE=0)

    @dataclass
    class MambaSpec:
        """Stub of the vllm interface class used for isinstance dispatch."""

        page_size_bytes: int = 256
        shapes: tuple = ()
        dtypes: tuple = ()

    class UniformTypeKVCacheSpecs:
        """Stub of the per-group spec wrapper."""

        def __init__(self, kv_cache_specs):
            self.kv_cache_specs = kv_cache_specs

    iface.AttentionSpec = AttentionSpec
    iface.MambaSpec = MambaSpec
    iface.UniformTypeKVCacheSpecs = UniformTypeKVCacheSpecs
    v1 = types.ModuleType("vllm.v1")
    v1.__path__ = []
    kv_cache_dir = types.ModuleType("vllm.v1.worker")
    kv_cache_dir.__path__ = []
    v1.worker = kv_cache_dir
    vllm.model_executor = types.SimpleNamespace(models=models)
    vllm.utils = utils
    vllm.v1 = v1
    for name, mod in {
        "vllm": vllm,
        "vllm.model_executor": types.SimpleNamespace(models=models),
        "vllm.model_executor.models": models,
        "vllm.utils": utils,
        "vllm.utils.math_utils": math_utils,
        "vllm.utils.torch_utils": torch_utils,
        "vllm.v1": v1,
        "vllm.v1.kv_cache_interface": iface,
        "vllm.v1.worker": kv_cache_dir,
    }.items():
        sys.modules[name] = mod
    return iface


import importlib.util
from pathlib import Path

# hybrid.py's contracts are pinned against the STUB interface classes above
# (``page_size_bytes`` is not an attribute of vLLM 0.32's real AttentionSpec),
# and the module must import identically whether or not a real vllm was
# already imported by an earlier test file in this session. So the stub graph
# is always installed, the module is loaded under a private name through
# spec_from_file_location, and the pre-existing vllm module entries (real or
# absent) are restored afterwards.
_STUB_ENTRIES = [
    "vllm",
    "vllm.model_executor",
    "vllm.model_executor.models",
    "vllm.utils",
    "vllm.utils.math_utils",
    "vllm.utils.torch_utils",
    "vllm.v1",
    "vllm.v1.kv_cache_interface",
    "vllm.v1.worker",
]
_SAVED = {name: sys.modules.get(name) for name in _STUB_ENTRIES}
_iface = _install_vllm_stubs()

_SOURCE = (
    Path(__file__).resolve().parents[4]
    / "vllm_fl"
    / "kv_cache"
    / "ascend"
    / "hybrid.py"
)
_spec = importlib.util.spec_from_file_location("supp_ascend_hybrid_under_test", _SOURCE)
hybrid = importlib.util.module_from_spec(_spec)
sys.modules["supp_ascend_hybrid_under_test"] = hybrid
try:
    _spec.loader.exec_module(hybrid)
finally:
    # Restore whatever was in sys.modules before (real vllm entries included).
    for name in _STUB_ENTRIES:
        if _SAVED[name] is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = _SAVED[name]

AttentionSpec = _iface.AttentionSpec
MambaSpec = _iface.MambaSpec
UniformTypeKVCacheSpecs = _iface.UniformTypeKVCacheSpecs


class TestUsesDenseHybridCache:
    """uses_dense_hybrid_cache model-type gate."""

    def test_qwen3_5_text_with_hybrid(self):
        """A hybrid qwen3_5_text model selects the dense layout."""
        cfg = types.SimpleNamespace(
            is_hybrid=True,
            hf_text_config=types.SimpleNamespace(model_type="qwen3_5_text"),
        )
        assert hybrid.uses_dense_hybrid_cache(cfg) is True

    def test_qwen3_5_moe_text_with_hybrid(self):
        """A hybrid qwen3_5_moe_text model also selects the dense layout."""
        cfg = types.SimpleNamespace(
            is_hybrid=True,
            hf_text_config=types.SimpleNamespace(model_type="qwen3_5_moe_text"),
        )
        assert hybrid.uses_dense_hybrid_cache(cfg) is True

    def test_other_model_type_rejected(self):
        """Non-GDN model types fall back to the non-dense path."""
        cfg = types.SimpleNamespace(
            is_hybrid=True,
            hf_text_config=types.SimpleNamespace(model_type="llama"),
        )
        assert hybrid.uses_dense_hybrid_cache(cfg) is False

    def test_non_hybrid_rejected(self):
        """is_hybrid=False short-circuits regardless of model type."""
        cfg = types.SimpleNamespace(
            is_hybrid=False,
            hf_text_config=types.SimpleNamespace(model_type="qwen3_5_text"),
        )
        assert hybrid.uses_dense_hybrid_cache(cfg) is False

    def test_missing_hf_config_raises_attribute_error(self):
        """A missing hf_text_config surfaces as AttributeError (no default)."""
        cfg = types.SimpleNamespace(is_hybrid=True)
        with pytest.raises(AttributeError):
            hybrid.uses_dense_hybrid_cache(cfg)


class _AlignConfig:
    """Config double for align_hybrid_block_size."""

    def __init__(self, conv_shape, state_shape, head_size=8, num_kv_heads=2):
        cache = types.SimpleNamespace(
            cache_dtype="auto",
            user_specified_block_size=False,
            block_size=0,
            mamba_page_size_padded=0,
            mamba_block_size=0,
            mamba_cache_mode="align",
        )
        conv_bytes = math.prod(conv_shape) * 2
        state_bytes = math.prod(state_shape) * 2
        self.model = types.SimpleNamespace(
            architecture="X",
            use_mla=False,
            dtype=torch.bfloat16,
            get_head_size=lambda: head_size,
            get_num_kv_heads=lambda pc: num_kv_heads,
            max_model_len=4096,
        )
        self.model_cls = types.SimpleNamespace(
            get_mamba_state_shape_from_config=lambda cfg: [conv_shape, state_shape],
            get_mamba_state_dtype_from_config=lambda cfg: [torch.bfloat16] * 2,
        )
        # vllm_config attribute names the function reads.
        self.parallel_config = types.SimpleNamespace()
        self.cache_config = cache
        self.model_config = self.model
        self._cache = cache
        self._conv_bytes = conv_bytes
        self._state_bytes = state_bytes


def _patch_registry(monkeypatch, cfg):
    """Route ModelRegistry.resolve_model_cls to the config's model class."""

    def fake_resolve(architecture, model_config=None):
        assert architecture == "X"
        return cfg.model_cls, None

    monkeypatch.setattr(hybrid.ModelRegistry, "resolve_model_cls", fake_resolve)


class TestAlignHybridBlockSize:
    """align_hybrid_block_size page arithmetic."""

    def test_alignment_computes_block_size(self, monkeypatch):
        """block_size = 128 * cdiv(state_bytes, 128 * key_token_bytes)."""
        # state: 128*2 = 256 bytes; key_token_bytes = 8 * 2 * 2 = 32
        # → block_size = 128 * cdiv(256, 128*32) = 128 * 1 = 128; 128*32=4096
        # needs state_bytes = 4096: shape (2, 32, 32) bf16 = 4096 bytes.
        cfg = _AlignConfig((1, 2), (2, 32, 32))
        _patch_registry(monkeypatch, cfg)
        hybrid.align_hybrid_block_size(cfg)
        key_token_bytes = 8 * 2 * 2
        expected = 128 * math.ceil(cfg._state_bytes / (128 * key_token_bytes))
        assert cfg.cache_config.block_size == expected
        assert (
            cfg.cache_config.mamba_page_size_padded
            == 2 * cfg._state_bytes + cfg._conv_bytes
        )

    def test_mamba_block_size_align_mode(self, monkeypatch):
        """mamba_cache_mode='align' keeps mamba_block_size == block_size."""
        cfg = _AlignConfig((1, 2), (2, 32, 32))
        cfg.cache_config.mamba_cache_mode = "align"
        _patch_registry(monkeypatch, cfg)
        hybrid.align_hybrid_block_size(cfg)
        assert cfg.cache_config.mamba_block_size == cfg.cache_config.block_size

    def test_mamba_block_size_non_align_mode(self, monkeypatch):
        """A non-'align' mamba mode sets mamba_block_size = max_model_len."""
        cfg = _AlignConfig((1, 2), (2, 32, 32))
        cfg.cache_config.mamba_cache_mode = "host"
        _patch_registry(monkeypatch, cfg)
        hybrid.align_hybrid_block_size(cfg)
        assert cfg.cache_config.mamba_block_size == cfg.model_config.max_model_len

    def test_mla_rejected(self, monkeypatch):
        """MLA models are rejected (unsupported state family)."""
        cfg = _AlignConfig((1, 2), (2, 32, 32))
        cfg.model.use_mla = True
        _patch_registry(monkeypatch, cfg)
        with pytest.raises(NotImplementedError):
            hybrid.align_hybrid_block_size(cfg)

    def test_single_state_rejected(self, monkeypatch):
        """Fewer than two state tensors is not conv+GDN."""
        cfg = _AlignConfig((1, 2), (2, 32, 32))
        cfg.model_cls.get_mamba_state_shape_from_config = lambda c: [(2, 32, 32)]
        _patch_registry(monkeypatch, cfg)
        with pytest.raises(NotImplementedError):
            hybrid.align_hybrid_block_size(cfg)

    def test_inverted_state_sizes_rejected(self, monkeypatch):
        """conv bytes >= state bytes violates the conv-then-GDN invariant."""
        cfg = _AlignConfig((2, 64, 64), (1, 2, 2))  # conv much larger
        _patch_registry(monkeypatch, cfg)
        with pytest.raises(NotImplementedError):
            hybrid.align_hybrid_block_size(cfg)

    def test_unalignable_pages_rejected(self, monkeypatch):
        """state_bytes not a multiple of 128*key_token_bytes raises."""
        cfg = _AlignConfig((1, 2), (3, 3, 3))  # 54 bytes: never aligns
        _patch_registry(monkeypatch, cfg)
        with pytest.raises(ValueError, match="align Ascend key"):
            hybrid.align_hybrid_block_size(cfg)

    def test_user_block_size_too_large_rejected(self, monkeypatch):
        """A user block_size above the required one is rejected."""
        cfg = _AlignConfig((1, 2), (2, 32, 32))
        cfg.cache_config.user_specified_block_size = True
        cfg.cache_config.block_size = 10**9  # far above the computed 128
        _patch_registry(monkeypatch, cfg)
        with pytest.raises(ValueError, match="preserve shared K/SSM"):
            hybrid.align_hybrid_block_size(cfg)


class TestPadAttentionSpecs:
    """pad_attention_specs global page-size application."""

    def test_large_attention_spec_untouched(self):
        """Attention specs already at/above the page size are unchanged."""
        spec = AttentionSpec(page_size_bytes=512)
        out = hybrid.pad_attention_specs({"a": spec}, page_size=256)
        # No padding applied: the field stays at its default.
        assert out["a"].page_size_padded is None
        assert out["a"].page_size_bytes == 512

    def test_non_attention_spec_untouched(self):
        """Mamba specs never receive the attention page padding."""
        spec = MambaSpec(page_size_bytes=64)
        out = hybrid.pad_attention_specs({"m": spec}, page_size=256)
        assert not hasattr(out["m"], "page_size_padded")


class TestDenseViews:
    """dense_attention_view / dense_mamba_views byte-slicing arithmetic."""

    def test_attention_view_slices_tail(self):
        """The view consumes the pool tail with exact dtype reinterpretation."""
        dtype = torch.float32
        payload = 2 * 3 * 4 * 4  # shape (2,3,4) float32
        raw = torch.zeros(payload + 24, dtype=torch.uint8)
        # The view starts at offset = raw.nbytes - payload; the LAST 4 bytes
        # of the raw buffer are the final float of the viewed tensor.
        raw[-4:].view(torch.float32).fill_(7.0)
        spec = types.SimpleNamespace(dtype=dtype)
        view = hybrid.dense_attention_view(raw, spec, (2, 3, 4))
        assert view.shape == (2, 3, 4)
        assert view.dtype is dtype
        # Flattened view order is row-major: the last element carries 7.0.
        assert view.flatten()[-1].item() == 7.0
        assert torch.all(view.flatten()[:-1] == 0.0)

    def test_attention_view_rejects_misaligned(self):
        """A payload offset not aligned to the dtype size is rejected."""
        raw = torch.zeros(31, dtype=torch.uint8)  # 31 % 4 != 0
        spec = types.SimpleNamespace(dtype=torch.float32)
        with pytest.raises(ValueError, match="backing"):
            hybrid.dense_attention_view(raw, spec, (2, 3, 2))

    def test_attention_view_rejects_oversized(self):
        """A payload larger than the backing is rejected."""
        raw = torch.zeros(8, dtype=torch.uint8)
        spec = types.SimpleNamespace(dtype=torch.float32)
        with pytest.raises(ValueError, match="backing"):
            hybrid.dense_attention_view(raw, spec, (2, 3, 4))

    def test_mamba_views_grouped_densely(self):
        """Each state type gets its own dense slab of num_blocks rows."""
        shapes = [(2, 4), (2, 8)]
        dtypes = [torch.float32, torch.bfloat16]
        num_blocks = 3
        total = 3 * (2 * 4 * 4 + 2 * 8 * 2)
        raw = torch.zeros(total, dtype=torch.uint8)
        # Mark the second slab's first row with a known bf16 pattern.
        first_slab = 3 * 2 * 4 * 4
        raw[first_slab : first_slab + 2].view(torch.bfloat16).fill_(1.0)
        views = hybrid.dense_mamba_views(raw, shapes, dtypes, num_blocks)
        assert len(views) == 2
        assert views[0].shape == (3, 2, 4)
        assert views[1].shape == (3, 2, 8)
        # Only the first bf16 element of slab 2 was marked with 1.0.
        assert views[1][0, 0, 0].item() == 1.0
        assert torch.all(views[1][0, 0, 1:] == 0.0)

    def test_mamba_views_rejects_short_backing(self):
        """A backing smaller than the slabs is rejected."""
        raw = torch.zeros(8, dtype=torch.uint8)
        with pytest.raises(ValueError, match="state backing"):
            hybrid.dense_mamba_views(raw, [(2, 4)], [torch.float32], 3)


class TestAllocateAscendKvCacheErrors:
    """allocate_ascend_kv_cache guard rails (CPU-drivable branches)."""

    def test_empty_tensors_returns_empty(self):
        """No cache tensors → empty views and planes."""
        cfg = types.SimpleNamespace(kv_cache_tensors=[])
        bind, mgr, planes = hybrid.allocate_ascend_kv_cache(
            cfg, torch.device("cpu"), None, {}, [], use_dense=True
        )
        assert bind == {} and mgr == {} and planes == []

    def test_host_resident_rejected(self):
        """Host-resident pools are rejected with NotImplementedError."""
        tensor = types.SimpleNamespace(host_resident=True)
        cfg = types.SimpleNamespace(kv_cache_tensors=[tensor])
        with pytest.raises(NotImplementedError, match="host-resident"):
            hybrid.allocate_ascend_kv_cache(
                cfg, torch.device("cpu"), None, {}, [], use_dense=True
            )


# ---------------------------------------------------------------------------
# allocate_ascend_kv_cache: the dense layout body
# ---------------------------------------------------------------------------


def _dense_config(
    conv_bytes=12,
    state_bytes=128,
    num_blocks=3,
    attention=True,
    mamba=True,
):
    """Build a KVCacheConfig double over one shared backing allocation.

    The page layout mirrors align_hybrid_block_size's contract:
    conv prefix, then K and V slabs each of state_bytes per block.
    """
    page_bytes = conv_bytes + 2 * state_bytes
    layer_names = []
    if attention:
        layer_names.append("model.layers.0.self_attn.attn")
    if mamba:
        layer_names.append("model.layers.0.mamba")

    class _Group:
        def __init__(self, spec, names):
            self.kv_cache_spec = spec
            self.layer_names = names

    groups = []
    if attention:
        attn = AttentionSpec(
            block_size=2,
            num_kv_heads=4,
            head_size=8,
            head_size_v=8,
            page_size_bytes=page_bytes,
            dtype=torch.float16,
            tokens_per_state=1,
        )
        groups.append(_Group(attn, layer_names[:1]))
    if mamba:
        mamba = MambaSpec(
            page_size_bytes=page_bytes,
            # (2, state_bytes//4) float16 covers exactly state_bytes bytes
            # (2*X*2): the GDN padding invariant page == conv + 2*state
            # holds for both spec families.
            shapes=((1, conv_bytes), (2, state_bytes // 4)),
            dtypes=(torch.uint8, torch.float16),
        )
        groups.append(_Group(mamba, layer_names[-1:]))

    total_size = num_blocks * page_bytes
    tensors = [
        types.SimpleNamespace(
            size=total_size,
            offset=0,
            block_stride=page_bytes,
            layer_stride=page_bytes,
            layers=[name],
            host_resident=False,
        )
        for name in layer_names
    ]
    return types.SimpleNamespace(
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
        num_blocks_of=lambda t: num_blocks,
    )


class _Layout:
    def __init__(self, name):
        self.name = name


class TestAllocateDenseHybrid:
    """The dense layout: bind/manager views and the three byte planes."""

    def test_dense_layout_builds_views_and_planes(self):
        """Attention pages yield kernel bind views, manager views and three
        conv/K/V planes over the shared backing."""
        cfg = _dense_config(conv_bytes=12, state_bytes=128, num_blocks=3)
        bind, manager, planes = hybrid.allocate_ascend_kv_cache(
            cfg,
            torch.device("cpu"),
            _Layout("LBNHC"),
            kernel_block_sizes={0: 1},
            attn_groups=[],
            use_dense=True,
        )
        attn_name = "model.layers.0.self_attn.attn"
        mamba_name = "model.layers.0.mamba"
        assert attn_name in bind and mamba_name in bind
        # Attention bind view: (2, num_blocks*ratio, kernel, heads, dim)
        # with ratio = block_size / kernel_block_size = 2 / 1.
        assert bind[attn_name].shape == (2, 3 * 2, 1, 4, 8)
        # Manager view: (num_blocks, 2, block, heads*dim) permuted BHNC.
        assert manager[attn_name].shape[0] == 3
        # Mamba bind view is the raw page row (num_blocks, 1, 1, page).
        assert bind[mamba_name].shape == (3, 1, 1, 268)
        # Three planes per pool: conv, K, V — all num_blocks rows.
        assert [p.shape[0] for p in planes] == [3, 3, 3]
        assert planes[0].shape == (3, 12)
        assert planes[1].shape == (3, 128)
        assert planes[2].shape == (3, 128)
        # The planes tile the whole backing exactly.
        assert sum(p.numel() for p in planes) == 3 * 268

    def test_dense_attention_kernel_stride_split(self):
        """A kernel block size below the manager block splits the kernel view
        and records the group's kernel_block_stride."""
        # With block_size=4 the attention state is 4*4*8*2 = 256 bytes, so
        # the coherent page is 12 + 2*256 = 524 and the Mamba spec's state
        # slab must match (2, 128) float16 = 256 bytes.
        conv_bytes, state_bytes = 12, 256
        page = conv_bytes + 2 * state_bytes
        cfg = _dense_config(
            conv_bytes=conv_bytes, state_bytes=state_bytes, num_blocks=3
        )
        # block_size=4 makes the attention state slab 4*4*8*2 = 256 bytes,
        # matching the mamba slab above (the two pools overlay coherently).
        cfg.kv_cache_groups[0].kv_cache_spec = AttentionSpec(
            block_size=4,
            num_kv_heads=4,
            head_size=8,
            head_size_v=8,
            page_size_bytes=page,
            dtype=torch.float16,
            tokens_per_state=1,
        )
        group = types.SimpleNamespace(
            kv_cache_spec=cfg.kv_cache_groups[0].kv_cache_spec,
            kernel_block_size=2,
            kernel_block_stride=None,
            kv_cache_group_id=0,
        )
        bind, _, _ = hybrid.allocate_ascend_kv_cache(
            cfg,
            torch.device("cpu"),
            _Layout("LBNHC"),
            kernel_block_sizes={0: 2},
            attn_groups=[group],
            use_dense=True,
        )
        assert group.kernel_block_stride == 4 // 2
        attn_name = "model.layers.0.self_attn.attn"
        assert bind[attn_name].shape == (2, 3 * 2, 2, 4, 8)
        # Mamba bind view keeps the raw page (conv + 2 * 256-byte slabs).
        assert bind["model.layers.0.mamba"].shape == (3, 1, 1, 524)

    def test_wrong_layout_rejected(self):
        """The dense layout requires LBNHC."""
        cfg = _dense_config()
        with pytest.raises(NotImplementedError, match="requires LBNHC"):
            hybrid.allocate_ascend_kv_cache(
                cfg, torch.device("cpu"), _Layout("LHBNC"), {}, [], use_dense=True
            )

    def test_non_dense_attention_requires_lhbnc(self):
        """The planar layout requires LHBNC for attention specs."""
        cfg = _dense_config(attention=True, mamba=False)
        with pytest.raises(NotImplementedError, match="requires LHBNC"):
            hybrid.allocate_ascend_kv_cache(
                cfg, torch.device("cpu"), _Layout("LBNHC"), {}, [], use_dense=False
            )

    def test_backing_sizes_must_match(self):
        """Dense tensors must share one backing size."""
        cfg = _dense_config()
        second = types.SimpleNamespace(
            **{**cfg.kv_cache_tensors[0].__dict__, "size": 999}
        )
        cfg.kv_cache_tensors.append(second)
        with pytest.raises(ValueError, match="one backing allocation"):
            hybrid.allocate_ascend_kv_cache(
                cfg, torch.device("cpu"), _Layout("LBNHC"), {}, [], use_dense=True
            )

    def test_layer_stride_must_be_compact(self):
        """Multi-layer pools need layer_stride >= pool_bytes."""
        cfg = _dense_config()
        attn_name = "model.layers.0.self_attn.attn"
        mamba_name = "model.layers.0.mamba"
        # Fold both layers into one pool with a sub-pool layer stride.
        tensor = cfg.kv_cache_tensors[0]
        tensor.layers = [attn_name, mamba_name]
        tensor.layer_stride = 1  # below the pool size
        cfg.kv_cache_tensors = [tensor]
        with pytest.raises(NotImplementedError, match="layer-compact"):
            hybrid.allocate_ascend_kv_cache(
                cfg, torch.device("cpu"), _Layout("LBNHC"), {}, [], use_dense=True
            )

    def test_pool_exceeding_backing_rejected(self):
        """A pool beyond the shared allocation is rejected."""
        cfg = _dense_config(num_blocks=3)
        cfg.num_blocks_of = lambda t: 10  # 10 blocks in a 3-block backing
        with pytest.raises(ValueError, match="exceeds its allocation"):
            hybrid.allocate_ascend_kv_cache(
                cfg, torch.device("cpu"), _Layout("LBNHC"), {}, [], use_dense=True
            )

    def test_overlaid_pools_with_different_layouts_rejected(self):
        """Two pools overlapping with different pool layouts fail.

        Both pools use valid attention pages of the same size; the second
        owns fewer blocks at an overlapping offset, so its pool layout
        tuple differs while its byte range overlaps the first pool.
        """
        conv_bytes, state_bytes = 12, 128
        page = conv_bytes + 2 * state_bytes
        spec = AttentionSpec(
            block_size=2,
            num_kv_heads=4,
            head_size=8,
            head_size_v=8,
            page_size_bytes=page,
            dtype=torch.float16,
            tokens_per_state=1,
        )
        name_a = "model.layers.0.self_attn.attn"
        name_b = "model.layers.1.self_attn.attn"

        class _Group:
            kv_cache_spec = spec
            layer_names = [name_a, name_b]

        tensor_a = types.SimpleNamespace(
            size=3 * page,
            offset=0,
            block_stride=page,
            layer_stride=page,
            layers=[name_a],
            host_resident=False,
        )
        tensor_b = types.SimpleNamespace(
            size=3 * page,
            offset=100,
            block_stride=page,
            layer_stride=page,
            layers=[name_b],
            host_resident=False,
        )

        def num_blocks_of(tensor):
            return 2 if tensor is tensor_b else 3

        cfg = types.SimpleNamespace(
            kv_cache_tensors=[tensor_a, tensor_b],
            kv_cache_groups=[_Group()],
            num_blocks_of=num_blocks_of,
        )
        with pytest.raises(ValueError, match="Overlaid Ascend dense pools"):
            hybrid.allocate_ascend_kv_cache(
                cfg, torch.device("cpu"), _Layout("LBNHC"), {0: 2}, [], use_dense=True
            )


class TestAllocatePlanarLayout:
    """The non-dense (LHBNC) layout through a stubbed upstream allocator."""

    def test_planar_builds_kernel_and_manager_views(self, monkeypatch):
        """Attention managers split into K/V planes and kernel views.

        The planar layout hosts attention-only groups: mixed
        attention/Mamba groups are rejected (covered separately). The
        upstream allocator returns a BHNC-shaped manager that is itself a
        permuted view of a K/V-first allocation — the memory order the
        production permute().view() reinterpretation requires.
        """
        attn = AttentionSpec(
            block_size=2,
            num_kv_heads=2,
            head_size=4,
            head_size_v=4,
            page_size_bytes=64,
            dtype=torch.float16,
            tokens_per_state=1,
        )
        attn_name = "model.layers.0.self_attn.attn"

        class _Group:
            kv_cache_spec = attn
            layer_names = [attn_name]

        cfg = types.SimpleNamespace(
            kv_cache_tensors=[types.SimpleNamespace(host_resident=False)],
            kv_cache_groups=[_Group()],
        )
        base = torch.arange(2 * 3 * 2 * 8).reshape(2, 3, 2, 8).float()
        manager_tensor = base.permute(1, 0, 2, 3)  # BHNC view
        upstream = {attn_name: manager_tensor}

        def fake_allocate(config, device, layout, kernel_block_sizes=None):
            assert kernel_block_sizes is None
            return upstream

        utils_mod = types.ModuleType("vllm.v1.worker.utils")
        utils_mod.allocate_kv_cache = fake_allocate
        monkeypatch.setitem(sys.modules, "vllm.v1.worker.utils", utils_mod)
        bind, manager, planes = hybrid.allocate_ascend_kv_cache(
            cfg,
            torch.device("cpu"),
            _Layout("LHBNC"),
            kernel_block_sizes={0: 2},
            attn_groups=[],
            use_dense=False,
        )
        assert manager is upstream
        # The attention bind view is the permuted kernel split of the manager.
        kernel = bind[attn_name]
        assert kernel.shape == (2, 3 * 1, 2, 2, 4)
        # The K plane of the kernel view is exactly base[0]'s rows.
        torch.testing.assert_close(kernel[0], base[0].reshape(3 * 1, 2, 2, 4))
        # Planes: the attention manager K and V halves.
        assert len(planes) == 2
        assert planes[0].shape[0] == 3

    def test_packed_and_planar_managers_share_scheduler_block_ids(self, monkeypatch):
        main = _iface.FullAttentionSpec(
            block_size=2,
            num_kv_heads=2,
            head_size=2,
            head_size_v=2,
            num_head_slots=1,
            dtype=torch.bfloat16,
        )
        index = _iface.MLAAttentionSpec(
            block_size=2,
            num_kv_heads=1,
            head_size=4,
            dtype=torch.bfloat16,
            cache_role="indexer",
        )
        dense = replace(main, num_head_slots=2)
        specs = {"dense": dense, "main": main, "index": index, "alias": index}
        groups = [
            types.SimpleNamespace(
                kv_cache_spec=UniformTypeKVCacheSpecs(specs), layer_names=list(specs)
            )
        ]
        cfg = types.SimpleNamespace(
            kv_cache_groups=groups,
            kv_cache_tensors=[types.SimpleNamespace(host_resident=False)],
        )
        # Three disjoint slabs in a single allocation. The index pages reserve
        # four extra elements per block; index and alias share the same rows.
        raw = torch.arange(132, dtype=torch.bfloat16)
        pages = {
            "dense": raw[:48].view(2, 3, 2, 4).transpose(0, 1),
            "main": raw[48:96].view(3, 1, 2, 8),
            "index": raw[96:].view(3, 12)[:, :8].view(3, 1, 2, 4),
        }
        pages["alias"] = pages["index"]
        monkeypatch.setitem(sys.modules, "vllm.v1.kv_cache_interface", _iface)
        worker = types.SimpleNamespace(allocate_kv_cache=lambda *a, **kw: pages)
        monkeypatch.setitem(sys.modules, "vllm.v1.worker.utils", worker)
        bound, managers, planes = hybrid.allocate_ascend_kv_cache(
            cfg, torch.device("cpu"), _Layout("LHBNC"), [2], [], False
        )
        assert managers is pages
        assert bound["main"] is pages["main"]
        assert bound["index"] is pages["index"]
        assert bound["dense"].shape == (2, 3, 2, 2, 2)
        assert bound["dense"].data_ptr() == raw.data_ptr()
        assert len(planes) == 4

        expected = raw.clone()
        for start, width, stride in ((0, 8, 8), (24, 8, 8), (48, 16, 16), (96, 8, 12)):
            expected[start : start + width] = raw[
                start + 2 * stride : start + 2 * stride + width
            ]
            expected[start + 2 * stride : start + 2 * stride + width] = raw[
                start : start + width
            ]
            expected[start + stride : start + stride + width] = 0
        hybrid.copy_block_planes(planes, [(0, 2), (2, 0)])
        hybrid.zero_block_planes(planes, [1])
        torch.testing.assert_close(raw, expected, rtol=0, atol=0)

        # A packed main overlaid on planar K/V assigns the same bytes
        # to different scheduler rows. Reject it before any block operation.
        pages["main"] = raw[:48].view(3, 1, 2, 8)
        cfg.kv_cache_groups = [
            types.SimpleNamespace(kv_cache_spec=spec, layer_names=[name])
            for name, spec in specs.items()
        ]
        with pytest.raises(ValueError, match="single allocated KV group"):
            hybrid.allocate_ascend_kv_cache(
                cfg, torch.device("cpu"), _Layout("LHBNC"), [2] * 4, [], False
            )

    def test_packed_cache_rejects_split_and_unrelated_specs(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "vllm.v1.kv_cache_interface", _iface)
        index = _iface.MLAAttentionSpec(
            block_size=4,
            num_kv_heads=1,
            head_size=4,
            dtype=torch.bfloat16,
            cache_role="indexer",
        )
        manager = torch.zeros((3, 1, 4, 4), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="unsplit manager blocks"):
            hybrid._attention_kernel_view(manager, index, 2)
        for spec in (
            replace(index, tokens_per_state=2),
            replace(index, cache_role="sparse"),
            replace(index, model_version="deepseek_v4"),
            replace(index, num_head_slots=2),
        ):
            with pytest.raises(NotImplementedError, match="single-slot"):
                hybrid._attention_kernel_view(manager, spec, 4)

    def test_planar_mixed_attention_mamba_rejected(self):
        """The planar layout cannot host both attention and Mamba specs."""
        cfg = _dense_config(attention=True, mamba=True)
        with pytest.raises(NotImplementedError, match="require the dense GDN"):
            hybrid.allocate_ascend_kv_cache(
                cfg, torch.device("cpu"), _Layout("LHBNC"), {}, [], use_dense=False
            )

    def test_uniform_type_spec_unwrapped(self):
        """UniformTypeKVCacheSpecs groups contribute their per-layer spec."""
        inner = AttentionSpec(
            block_size=2,
            num_kv_heads=2,
            head_size=4,
            head_size_v=4,
            page_size_bytes=64,
            dtype=torch.float16,
            tokens_per_state=1,
        )

        class _Group:
            kv_cache_spec = UniformTypeKVCacheSpecs({"model.layers.0.mamba": inner})
            layer_names = ["model.layers.0.mamba"]

        cfg = types.SimpleNamespace(
            kv_cache_tensors=[types.SimpleNamespace(host_resident=False)],
            kv_cache_groups=[_Group()],
        )
        specs, group_ids = hybrid._layer_specs(cfg)
        assert specs["model.layers.0.mamba"] is inner
        assert group_ids["model.layers.0.mamba"] == 0

    def test_dense_byte_backing_guard(self):
        """dense_mamba_views rejects non-byte backings."""
        with pytest.raises(ValueError, match="byte backing"):
            hybrid.dense_mamba_views(torch.zeros(4, 2), [(2, 2)], [torch.float16], 2)

    def test_dense_conv_prefix_guard(self):
        """A page smaller than 2 attention state slabs is rejected."""
        conv_bytes, state_bytes = 12, 128
        page = conv_bytes + 2 * state_bytes
        cfg = _dense_config(conv_bytes=conv_bytes, state_bytes=state_bytes)
        # Inflate the attention head count so 2*state_bytes exceeds the page.
        cfg.kv_cache_groups[0].kv_cache_spec = AttentionSpec(
            block_size=2,
            num_kv_heads=16,
            head_size=8,
            head_size_v=8,
            page_size_bytes=page,
            dtype=torch.float16,
            tokens_per_state=1,
        )
        with pytest.raises(ValueError, match="convolution prefix"):
            hybrid.allocate_ascend_kv_cache(
                cfg, torch.device("cpu"), _Layout("LBNHC"), {0: 1}, [], use_dense=True
            )

    def test_dense_kernel_divisibility_guard(self):
        """A kernel size not dividing the attention block is rejected."""
        conv_bytes, state_bytes = 12, 128
        cfg = _dense_config(conv_bytes=conv_bytes, state_bytes=state_bytes)
        with pytest.raises(ValueError, match="divide its manager block"):
            hybrid.allocate_ascend_kv_cache(
                cfg,
                torch.device("cpu"),
                _Layout("LBNHC"),
                kernel_block_sizes={0: 3},  # 2 % 3 != 0
                attn_groups=[],
                use_dense=True,
            )

    def test_planar_mamba_passthrough(self, monkeypatch):
        """A Mamba-only planar config passes the manager through as both the
        bind view and a plane (no attention kernel split)."""
        mamba = MambaSpec(page_size_bytes=32, shapes=((1, 16),), dtypes=(torch.uint8,))
        mamba_name = "model.layers.0.mamba"

        class _Group:
            kv_cache_spec = mamba
            layer_names = [mamba_name]

        cfg = types.SimpleNamespace(
            kv_cache_tensors=[types.SimpleNamespace(host_resident=False)],
            kv_cache_groups=[_Group()],
        )
        upstream = {mamba_name: torch.zeros(3, 4, 8)}

        def fake_allocate(config, device, layout, kernel_block_sizes=None):
            return upstream

        utils_mod = types.ModuleType("vllm.v1.worker.utils")
        utils_mod.allocate_kv_cache = fake_allocate
        monkeypatch.setitem(sys.modules, "vllm.v1.worker.utils", utils_mod)
        bind, manager, planes = hybrid.allocate_ascend_kv_cache(
            cfg,
            torch.device("cpu"),
            _Layout("LHBNC"),
            kernel_block_sizes={},
            attn_groups=[],
            use_dense=False,
        )
        assert bind[mamba_name] is upstream[mamba_name]
        # The returned plane is the manager's deduplicated byte view.
        assert len(planes) == 1
        assert planes[0].data_ptr() == upstream[mamba_name].data_ptr()
        assert planes[0].dtype == torch.uint8

    def test_dense_gdn_padding_guard(self):
        """A Mamba spec whose state bytes disagree with the page is rejected."""
        conv_bytes, state_bytes = 12, 128
        page = conv_bytes + 2 * state_bytes
        cfg = _dense_config(attention=False, mamba=True)
        # The config's page is conv + 2*state, but a mis-declared mamba
        # spec claims half the state bytes — its padding check fails.
        cfg.kv_cache_groups[0].kv_cache_spec = MambaSpec(
            page_size_bytes=page,
            shapes=((1, conv_bytes), (2, state_bytes // 8)),
            dtypes=(torch.uint8, torch.float16),
        )
        with pytest.raises(ValueError, match="padding must match"):
            hybrid.allocate_ascend_kv_cache(
                cfg, torch.device("cpu"), _Layout("LBNHC"), {}, [], use_dense=True
            )

    def test_planar_unsupported_spec_rejected(self, monkeypatch):
        """A spec that is neither attention nor Mamba is rejected."""

        class _Other:
            pass

        other_name = "model.layers.0.other"

        class _Group:
            kv_cache_spec = _Other()
            layer_names = [other_name]

        cfg = types.SimpleNamespace(
            kv_cache_tensors=[types.SimpleNamespace(host_resident=False)],
            kv_cache_groups=[_Group()],
        )

        def fake_allocate(config, device, layout, kernel_block_sizes=None):
            return {other_name: torch.zeros(1)}

        utils_mod = types.ModuleType("vllm.v1.worker.utils")
        utils_mod.allocate_kv_cache = fake_allocate
        monkeypatch.setitem(sys.modules, "vllm.v1.worker.utils", utils_mod)
        with pytest.raises(NotImplementedError, match="Unsupported Ascend KV spec"):
            hybrid.allocate_ascend_kv_cache(
                cfg,
                torch.device("cpu"),
                _Layout("LHBNC"),
                kernel_block_sizes={},
                attn_groups=[],
                use_dense=False,
            )

    def test_attention_kernel_view_rejects_bad_manager(self):
        """A manager not matching the spec's axes raises NotImplementedError."""
        spec = AttentionSpec(
            block_size=2,
            num_kv_heads=2,
            head_size=4,
            head_size_v=4,
            page_size_bytes=64,
            dtype=torch.float16,
            tokens_per_state=1,
        )
        # ndim=3 breaks the BHNC contract.
        with pytest.raises(NotImplementedError, match="manager attention view"):
            hybrid._attention_kernel_view(torch.zeros(2, 2, 4), spec, 2)

    def test_attention_kernel_view_rejects_indivisible_kernel(self):
        """A kernel block size not dividing the manager block is rejected."""
        spec = AttentionSpec(
            block_size=4,
            num_kv_heads=2,
            head_size=4,
            head_size_v=4,
            page_size_bytes=64,
            dtype=torch.float16,
            tokens_per_state=1,
        )
        manager = torch.zeros(3, 2, 4, 8)
        with pytest.raises(ValueError, match="divide its manager block"):
            hybrid._attention_kernel_view(manager, spec, 3)

    def test_attention_kernel_view_permutes(self):
        """A conforming manager permutes to the (2, B*ratio, k, H, D) view."""
        spec = AttentionSpec(
            block_size=4,
            num_kv_heads=2,
            head_size=4,
            head_size_v=4,
            page_size_bytes=64,
            dtype=torch.float16,
            tokens_per_state=1,
        )
        # The production permute().view() requires the manager to be a BHNC
        # view of a K/V-first allocation (the upstream LHBNC memory order):
        # undoing the permute restores view-compatible strides.
        base = torch.arange(2 * 3 * 4 * 8).reshape(2, 3, 4, 8).float()
        manager = base.permute(1, 0, 2, 3)
        view = hybrid._attention_kernel_view(manager, spec, 2)
        assert view.shape == (2, 3 * 2, 2, 2, 4)
        # The K plane (index 0) is base[0]'s rows reinterpreted.
        torch.testing.assert_close(view[0], base[0].reshape(3 * 2, 2, 2, 4))
