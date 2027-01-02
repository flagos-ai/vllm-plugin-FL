# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for remaining vllm_fl.kv_cache.ascend.hybrid branches.

The sibling files ``test_ascend_hybrid_gaps.py`` and
``test_hybrid_block_planes.py`` already exercise the layout arithmetic,
view slicing and block-plane row operations. This file closes the branches
they leave open:

* ``align_hybrid_block_size`` with an explicit (non-"auto") ``cache_dtype``,
  which resolves the key-token dtype through ``STR_DTYPE_TO_TORCH_DTYPE``
  instead of the model dtype;
* ``pad_attention_specs`` actually padding an attention spec whose page is
  smaller than the global hybrid page size (the sibling file only asserts
  the untouched paths);
* ``uses_dense_hybrid_cache`` with an ``hf_text_config`` that carries no
  ``model_type`` at all (getattr default branch);
* the dense allocation path's ``MambaSpec`` state-family guards (wrong
  state count and inverted conv/state sizes) and the dense unsupported-spec
  raise, which the sibling file only covers on the planar path.

``hybrid.py`` imports vllm at module level, so the stub vllm graph below
only fakes the external boundary; the functions under test run unmodified
on plain CPU tensors. Unlike the sibling files (which install the stubs at
collection time), every test here installs the stubs through ``monkeypatch``
and loads the module under a fresh private name, so nothing leaks into
other files in the same session.
"""

import importlib.util
import math
import sys
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_SOURCE = (
    Path(__file__).resolve().parents[4]
    / "vllm_fl"
    / "kv_cache"
    / "ascend"
    / "hybrid.py"
)
_LOAD_IDS = count()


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
class MambaSpec:
    """Stub of the vllm interface class used for isinstance dispatch."""

    page_size_bytes: int = 256
    shapes: tuple = ()
    dtypes: tuple = ()


class UniformTypeKVCacheSpecs:
    """Stub of the per-group spec wrapper."""

    def __init__(self, kv_cache_specs):
        self.kv_cache_specs = kv_cache_specs


def _leaf(name, **attrs):
    module = ModuleType(name)
    module.__dict__.update(attrs)
    return module


def _load_hybrid(monkeypatch):
    """Install the vllm stub graph and load hybrid.py under a private name.

    Only the exact module names hybrid.py imports are stubbed: with the
    full dotted name already in ``sys.modules`` the import system never
    walks (or imports) the parent packages, so no fabricated ``__path__``
    graph beyond the leaves is required.
    """
    models = _leaf(
        "vllm.model_executor.models",
        ModelRegistry=SimpleNamespace(resolve_model_cls=lambda *a, **k: (None, None)),
    )
    math_utils = _leaf("vllm.utils.math_utils", cdiv=lambda a, b: -(-a // b))

    def get_dtype_size(dtype):
        """Independent dtype-size oracle (matches torch's element_size)."""
        return torch.empty((), dtype=dtype).element_size()

    torch_utils = _leaf(
        "vllm.utils.torch_utils",
        STR_DTYPE_TO_TORCH_DTYPE={
            "auto": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        },
        get_dtype_size=get_dtype_size,
    )
    iface = _leaf(
        "vllm.v1.kv_cache_interface",
        AttentionSpec=AttentionSpec,
        MambaSpec=MambaSpec,
        UniformTypeKVCacheSpecs=UniformTypeKVCacheSpecs,
    )
    stubs = {
        "vllm": _leaf("vllm"),
        "vllm.model_executor": _leaf("vllm.model_executor", models=models),
        "vllm.model_executor.models": models,
        "vllm.utils": _leaf("vllm.utils"),
        "vllm.utils.math_utils": math_utils,
        "vllm.utils.torch_utils": torch_utils,
        "vllm.v1": _leaf("vllm.v1"),
        "vllm.v1.kv_cache_interface": iface,
        "vllm.v1.worker": _leaf("vllm.v1.worker"),
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location(
        f"_fl_kv_extra_hybrid_{next(_LOAD_IDS)}", _SOURCE
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestUsesDenseHybridCacheDefaults:
    """uses_dense_hybrid_cache getattr-default model-type gate."""

    def test_missing_model_type_rejected(self, monkeypatch):
        """An hf_text_config without model_type falls back to False."""
        hybrid = _load_hybrid(monkeypatch)
        cfg = SimpleNamespace(is_hybrid=True, hf_text_config=SimpleNamespace())
        assert hybrid.uses_dense_hybrid_cache(cfg) is False


class _AlignConfig:
    """Config double for align_hybrid_block_size."""

    def __init__(self, conv_shape, state_shape, head_size=8, num_kv_heads=2):
        cache = SimpleNamespace(
            cache_dtype="auto",
            user_specified_block_size=False,
            block_size=0,
            mamba_page_size_padded=0,
            mamba_block_size=0,
            mamba_cache_mode="align",
        )
        conv_bytes = math.prod(conv_shape) * 2
        state_bytes = math.prod(state_shape) * 2
        self.model = SimpleNamespace(
            architecture="X",
            use_mla=False,
            dtype=torch.bfloat16,
            get_head_size=lambda: head_size,
            get_num_kv_heads=lambda pc: num_kv_heads,
            max_model_len=4096,
        )
        self.model_cls = SimpleNamespace(
            get_mamba_state_shape_from_config=lambda cfg: [conv_shape, state_shape],
            get_mamba_state_dtype_from_config=lambda cfg: [torch.bfloat16] * 2,
        )
        self.parallel_config = SimpleNamespace()
        self.cache_config = cache
        self.model_config = self.model
        self._cache = cache
        self._conv_bytes = conv_bytes
        self._state_bytes = state_bytes


def _patch_registry(monkeypatch, hybrid, cfg):
    """Route ModelRegistry.resolve_model_cls to the config's model class."""

    def fake_resolve(architecture, model_config=None):
        assert architecture == "X"
        return cfg.model_cls, None

    monkeypatch.setattr(hybrid.ModelRegistry, "resolve_model_cls", fake_resolve)


class TestAlignHybridBlockSizeExplicitDtype:
    """align_hybrid_block_size with a non-auto cache_dtype."""

    def test_explicit_cache_dtype_resolves_dtype_table(self, monkeypatch):
        """cache_dtype='float32' sizes key tokens with 4 bytes, not the
        model's 2-byte bfloat16."""
        # state: (2, 64, 64) bf16 = 16384 bytes; conv: (1, 2) bf16 = 4.
        cfg = _AlignConfig((1, 2), (2, 64, 64))
        cfg.cache_config.cache_dtype = "float32"
        hybrid = _load_hybrid(monkeypatch)
        _patch_registry(monkeypatch, hybrid, cfg)
        hybrid.align_hybrid_block_size(cfg)
        # key_token_bytes = 8 heads-dim * 2 kv heads * 4 bytes = 64;
        # block_size = 128 * cdiv(16384, 128*64) = 256; 256*64 == 16384.
        assert cfg.cache_config.block_size == 256
        assert (
            cfg.cache_config.mamba_page_size_padded
            == 2 * cfg._state_bytes + cfg._conv_bytes
        )

    def test_auto_cache_dtype_uses_model_dtype(self, monkeypatch):
        """cache_dtype='auto' keeps the model's bfloat16 key-token sizing."""
        cfg = _AlignConfig((1, 2), (2, 64, 64))
        hybrid = _load_hybrid(monkeypatch)
        _patch_registry(monkeypatch, hybrid, cfg)
        hybrid.align_hybrid_block_size(cfg)
        # key_token_bytes = 8 * 2 * 2 = 32; block = 128 * cdiv(16384, 4096) = 512.
        assert cfg.cache_config.block_size == 512


class TestPadAttentionSpecsPadding:
    """pad_attention_specs global page-size application."""

    def test_small_attention_spec_receives_padding(self, monkeypatch):
        """An attention page below the hybrid page size is padded via
        dataclasses.replace; the original spec stays untouched."""
        hybrid = _load_hybrid(monkeypatch)
        spec = AttentionSpec(page_size_bytes=64)
        out = hybrid.pad_attention_specs({"a": spec}, page_size=256)
        assert out["a"] is not spec
        assert out["a"].page_size_padded == 256
        assert out["a"].page_size_bytes == 64
        assert out["a"].block_size == spec.block_size
        assert spec.page_size_padded is None

    def test_mixed_specs_pad_only_small_attention(self, monkeypatch):
        """Only attention specs below the page size get padded; large
        attention specs and mamba specs pass through unchanged."""
        hybrid = _load_hybrid(monkeypatch)
        small = AttentionSpec(page_size_bytes=64)
        large = AttentionSpec(page_size_bytes=1024)
        mamba = MambaSpec(page_size_bytes=32)
        out = hybrid.pad_attention_specs(
            {"s": small, "l": large, "m": mamba}, page_size=256
        )
        assert out["s"].page_size_padded == 256
        assert out["l"] is large
        assert out["l"].page_size_padded is None
        assert out["m"] is mamba


def _dense_mamba_only_config(spec, page_bytes=76, num_blocks=4):
    """A single-group dense config hosting only the given mamba-style spec."""
    name = "model.layers.0.mamba"

    class _Group:
        kv_cache_spec = spec
        layer_names = [name]

    tensor = SimpleNamespace(
        size=num_blocks * page_bytes,
        offset=0,
        block_stride=page_bytes,
        layer_stride=page_bytes,
        layers=[name],
        host_resident=False,
    )
    return SimpleNamespace(
        kv_cache_tensors=[tensor],
        kv_cache_groups=[_Group()],
        num_blocks_of=lambda t: num_blocks,
    )


class _Layout:
    def __init__(self, name):
        self.name = name


class TestDenseMambaStateFamilyGuards:
    """Dense-path MambaSpec guards the sibling files leave uncovered."""

    def test_inverted_state_family_rejected(self, monkeypatch):
        """conv bytes >= state bytes violates the conv-then-GDN invariant
        inside the dense allocator."""
        hybrid = _load_hybrid(monkeypatch)
        spec = MambaSpec(
            page_size_bytes=76,
            shapes=((64,), (2,)),
            dtypes=(torch.uint8, torch.uint8),
        )
        cfg = _dense_mamba_only_config(spec)
        with pytest.raises(NotImplementedError, match="convolution \\+ GDN state"):
            hybrid.allocate_ascend_kv_cache(
                cfg, torch.device("cpu"), _Layout("LBNHC"), {}, [], use_dense=True
            )

    def test_three_state_tensors_rejected(self, monkeypatch):
        """More than two state tensors is not a conv+GDN state family."""
        hybrid = _load_hybrid(monkeypatch)
        spec = MambaSpec(
            page_size_bytes=76,
            shapes=((1,), (2,), (3,)),
            dtypes=(torch.uint8, torch.uint8, torch.uint8),
        )
        cfg = _dense_mamba_only_config(spec)
        with pytest.raises(NotImplementedError, match="convolution \\+ GDN state"):
            hybrid.allocate_ascend_kv_cache(
                cfg, torch.device("cpu"), _Layout("LBNHC"), {}, [], use_dense=True
            )


class TestDenseUnsupportedSpec:
    """The dense path's non-attention/non-mamba spec raise."""

    def test_dense_unsupported_spec_rejected(self, monkeypatch):
        """The sibling file covers this raise on the planar path only; the
        dense allocation rejects unknown specs with the same error."""
        hybrid = _load_hybrid(monkeypatch)
        spec = SimpleNamespace(page_size_bytes=76)
        cfg = _dense_mamba_only_config(spec)
        with pytest.raises(NotImplementedError, match="Unsupported Ascend KV spec"):
            hybrid.allocate_ascend_kv_cache(
                cfg, torch.device("cpu"), _Layout("LBNHC"), {}, [], use_dense=True
            )
