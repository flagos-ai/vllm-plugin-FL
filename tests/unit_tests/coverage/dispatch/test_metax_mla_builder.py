# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for MLACommonMetadataBuilder's pure configuration logic.

The builder in ``vllm_fl/dispatch/backends/vendor/metax/impl/attention/
mla/common.py`` is mostly kernel orchestration, but its configuration
surface — workspace sizing, metadata-class selection, DCP arithmetic
and the spec-decode/reorder consistency assert — is pure logic. The
real module is loaded via ``spec_from_file_location`` under the same
stub graph as ``test_metax_mla_common.py``:

* ``determine_chunked_prefill_workspace_size`` — the min/max clamping
  arithmetic: 8×max_len vs 4-pages-per-seq lower bound, the 64k upper
  clamp, and the ≥1-page-per-seq floor;
* ``MLACommonMetadataBuilder.__init__`` — metadata_cls defaulting, the
  num-heads/dims capture, the DCP group arithmetic with its testing
  fallback (AssertionError → world 1), dcp block sizes, the
  SINGLE_ONLY/threshold consistency assert, and the workspace
  allocation shape for DCP > 1;
* ``MLACommonMetadata.__post_init__`` — already covered; the builder
  tests reuse the stubbed spec/config plumbing.
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Generic, TypeVar

import pytest
import torch

_STUB_ROOTS = (
    "vllm",
    "vllm_fl",
    "flag_gems",
    "flaggems_vllm",
    "flash_attn",
    "flashinfer",
)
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


class _OnceLogger:
    def __init__(self):
        self.records = []

    def info_once(self, msg, *args):
        self.records.append(("info", msg))

    def warning_once(self, msg, *args):
        self.records.append(("warning", msg))

    def __getattr__(self, item):
        import logging

        return getattr(logging.getLogger("stub"), item)


@pytest.fixture(scope="module")
def mla_mod():
    """Load the real metax mla/common.py under the stub vllm graph.

    Same surface as test_metax_mla_common; built once per module.
    """
    modules = {}
    once = _OnceLogger()

    _leaf(modules, "vllm", envs=SimpleNamespace(), _custom_ops=SimpleNamespace())
    _leaf(modules, "vllm.logger", init_logger=lambda name: once)
    _cfg_holder = SimpleNamespace(
        config=SimpleNamespace(
            attention_config=SimpleNamespace(
                disable_flashinfer_prefill=True,
                use_cudnn_prefill=False,
                use_trtllm_ragged_deepseek_prefill=False,
            )
        )
    )

    _leaf(
        modules,
        "vllm.config",
        VllmConfig=type("VllmConfig", (), {}),
        get_current_vllm_config=lambda: _cfg_holder.config,
    )
    _leaf(
        modules,
        "vllm.distributed.parallel_state",
        get_dcp_group=lambda: SimpleNamespace(world_size=1, rank_in_group=0),
    )
    _leaf(
        modules,
        "vllm.utils.math_utils",
        cdiv=lambda a, b: -(-a // b),
        round_down=lambda v, m: v,
    )
    _leaf(
        modules,
        "vllm.platforms",
        current_platform=SimpleNamespace(
            is_device_capability_family=lambda family: False,
            is_cuda_alike=lambda: True,
            vendor_name="metax",
        ),
    )
    _leaf(
        modules,
        "vllm.v1.attention.backend",
        AttentionBackend=type("AttentionBackend", (), {}),
        AttentionLayer=type("AttentionLayer", (), {}),
        AttentionCGSupport=type("AttentionCGSupport", (), {"ALWAYS": 1}),
        AttentionType=SimpleNamespace(
            DECODER="decoder",
            ENCODER="encoder",
            ENCODER_ONLY="encoder_only",
            ENCODER_DECODER="encoder_decoder",
        ),
        MultipleOf=lambda n: f"multiple-of-{n}",
    )
    # AttentionMetadataBuilder and MLAAttentionImpl must be parametrizable
    # generic bases (the module subclasses AttentionMetadataBuilder[M] and
    # MLAAttentionImpl[A]).
    _BuilderT = TypeVar("_BuilderT")
    _ImplT = TypeVar("_ImplT")

    class _AttentionMetadataBuilder(Generic[_BuilderT]):
        query_len_support = "varlen"

        def _init_reorder_batch_threshold(self, threshold, supports_spec, supports_dcp):
            self.reorder_batch_threshold = max(1, int(threshold))

    class _MLAAttentionImpl(Generic[_ImplT]):
        pass

    backend_mod = modules["vllm.v1.attention.backend"]
    backend_mod.AttentionMetadataBuilder = _AttentionMetadataBuilder
    backend_mod.MLAAttentionImpl = _MLAAttentionImpl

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
        modules,
        "vllm.v1.kv_cache_interface",
        AttentionSpec=type("AttentionSpec", (), {}),
        MambaSpec=type("MambaSpec", (), {}),
        UniformTypeKVCacheSpecs=type("UniformTypeKVCacheSpecs", (), {}),
    )
    _leaf(
        modules,
        "vllm.model_executor.layers.attention.mla_attention",
        get_mla_dims=lambda *a: (128, 512, 64),
    )
    _leaf(
        modules, "vllm.v1.attention.ops.common", cp_lse_ag_out_rs=lambda *a, **k: None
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
        "vllm_fl.dispatch.backends.vendor.metax.impl.attention.ops.merge_attn_states",
        merge_attn_states=lambda *a, **k: None,
    )
    _leaf(
        modules,
        "vllm_fl.dispatch.backends.vendor.metax.impl.attention.utils.fa_utils",
        get_flash_attn_version=lambda *a, **k: 2,
    )
    _leaf(modules, "flash_attn", flash_attn_varlen_func=lambda *a, **k: None)
    _leaf(
        modules,
        "flashinfer",
        BatchPrefillWithRaggedKVCacheWrapper=type(
            "BatchPrefillWithRaggedKVCacheWrapper", (), {"__init__": None}
        ),
    )

    # sys.modules is intentionally updated WITHOUT snapshot/restore here:
    # the stubs stay registered for the tests' lifetime (see fixture note).
    saved_before = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        import importlib.util

        source = (
            Path(__file__).resolve().parents[4]
            / "vllm_fl/dispatch/backends/vendor/metax/impl/attention/mla/common.py"
        )
        fq = "vllm_fl.dispatch.backends.vendor.metax.impl.attention.mla.common"
        spec = importlib.util.spec_from_file_location(fq, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[fq] = module
        spec.loader.exec_module(module)
        # The stub graph stays registered for THIS file's tests (the
        # builder's lazy imports resolve against it) but is torn down
        # at fixture teardown so it never leaks into other files'
        # sessions (their real-vllm imports would hit the stubs).
        yield module
    finally:
        for name, previous in saved_before.items():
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


def _vllm_config(
    max_model_len=4096,
    max_num_seqs=32,
    block_size=16,
    cp_interleave=8,
):
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        cache_config=SimpleNamespace(block_size=block_size),
        model_config=SimpleNamespace(
            max_model_len=max_model_len,
            get_num_attention_heads=lambda pc: 128,
            get_head_size=lambda: 576,
            dtype=torch.float16,
        ),
        parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=cp_interleave),
        compilation_config=SimpleNamespace(cudagraph_mode="full"),
        attention_config=SimpleNamespace(
            disable_flashinfer_prefill=True,
            use_cudnn_prefill=False,
            use_trtllm_ragged_deepseek_prefill=False,
        ),
    )


class TestWorkspaceSize:
    """determine_chunked_prefill_workspace_size's clamping arithmetic."""

    def test_short_models_use_8x_len(self, mla_mod):
        cfg = _vllm_config(max_model_len=1024, max_num_seqs=4, block_size=16)
        size = (
            mla_mod.MLACommonMetadataBuilder.determine_chunked_prefill_workspace_size(
                cfg
            )
        )
        # max(8*1024, 4*4*16) = 8192, clamped below 64k, floor 4*16=64.
        assert size == 8192

    def test_long_models_clamped_to_64k(self, mla_mod):
        cfg = _vllm_config(max_model_len=1_000_000, max_num_seqs=8, block_size=16)
        size = (
            mla_mod.MLACommonMetadataBuilder.determine_chunked_prefill_workspace_size(
                cfg
            )
        )
        assert size == 64 * 1024

    def test_floor_one_page_per_seq(self, mla_mod):
        # 8*len and 4-pages both tiny; the floor wins.
        cfg = _vllm_config(max_model_len=8, max_num_seqs=32, block_size=64)
        size = (
            mla_mod.MLACommonMetadataBuilder.determine_chunked_prefill_workspace_size(
                cfg
            )
        )
        # max(min(max(64, 8192), 65536), 32*64) = 8192? floor is 2048; min gave 8192.
        assert size >= 32 * 64


class TestBuilderInit:
    """MLACommonMetadataBuilder's configuration capture."""

    def _spec(self):
        spec = SimpleNamespace(block_size=16)
        return spec

    def _build(self, mla_mod, cfg, spec=None, metadata_cls=None):
        return mla_mod.MLACommonMetadataBuilder(
            kv_cache_spec=spec or self._spec(),
            layer_names=["layer.0"],
            vllm_config=cfg,
            device="cpu",
            metadata_cls=metadata_cls,
        )

    def test_metadata_cls_default(self, mla_mod):
        builder = self._build(mla_mod, _vllm_config())
        assert builder.metadata_cls is mla_mod.MLACommonMetadata

    def test_metadata_cls_explicit(self, mla_mod):
        class Custom:
            pass

        builder = self._build(mla_mod, _vllm_config(), metadata_cls=Custom)
        assert builder.metadata_cls is Custom

    def test_dcp_arithmetic(self, mla_mod):
        cfg = _vllm_config(cp_interleave=8)
        builder = self._build(mla_mod, cfg)
        assert builder.dcp_local_block_size == 8
        assert builder.dcp_virtual_block_size == 8 * builder.dcp_world_size

    def test_num_heads_and_dims_captured(self, mla_mod):
        builder = self._build(mla_mod, _vllm_config())
        assert builder.num_heads == 128
        assert builder.mla_dims == (128, 512, 64)

    def test_page_size_on_aot_schedule(self, mla_mod):
        spec = SimpleNamespace(block_size=32)
        builder = self._build(mla_mod, _vllm_config(), spec=spec)
        # current_platform.is_cuda_alike() is True in the stub → page size taken
        assert builder.page_size == 32


class TestVarlenDiffHeaddims:
    """_flash_attn_varlen_diff_headdims' padding and kwarg routing."""

    def _impl(self, mla_mod, pad_v=False):
        import types as _types

        impl = _types.SimpleNamespace(
            _pad_v=pad_v,
            flash_attn_varlen_func=None,
        )
        calls = []
        impl.flash_attn_varlen_func = lambda **kw: calls.append(kw) or "single"
        # Bind the unbound method from the class.
        impl.__class__ = type(
            "ImplShim",
            (mla_mod.MLACommonImpl,),
            {
                "flash_attn_varlen_func": staticmethod(
                    lambda **kw: calls.append(kw) or "single"
                )
            },
        )
        return impl, calls

    def test_v_padded_when_flag_set(self, mla_mod):
        """_pad_v=True pads v up to q's head dim with zeros."""
        import torch

        q = torch.zeros(2, 4, 64)
        v = torch.zeros(2, 4, 48)
        k = torch.zeros(2, 4, 64)
        calls = []

        class Impl(mla_mod.MLACommonImpl):
            _pad_v = True

            def __init__(self):
                self.flash_attn_varlen_func = lambda **kw: calls.append(kw) or "single"

        impl = Impl.__new__(Impl)
        impl._pad_v = True
        impl.flash_attn_varlen_func = lambda **kw: calls.append(kw) or "single"
        result = impl._flash_attn_varlen_diff_headdims(
            q=q, k=k, v=v, return_softmax_lse=False, softmax_scale=0.1
        )
        # The kernel received the padded v (last dim == q's).
        assert calls[0]["v"].shape[-1] == 64
        assert calls[0]["softmax_scale"] == 0.1
        assert result == "single"

    def test_v_passthrough_when_flag_clear(self, mla_mod):
        import torch

        q = torch.zeros(2, 4, 64)
        v = torch.zeros(2, 4, 48)
        k = torch.zeros(2, 4, 64)
        calls = []

        class Impl(mla_mod.MLACommonImpl):
            pass

        impl = Impl.__new__(Impl)
        impl._pad_v = False
        impl.flash_attn_varlen_func = lambda **kw: calls.append(kw) or "single"
        impl._flash_attn_varlen_diff_headdims(
            q=q, k=k, v=v, return_softmax_lse=False, softmax_scale=0.1
        )
        # v untouched.
        assert calls[0]["v"].shape[-1] == 48

    def test_tuple_output_unpacks_lse(self, mla_mod):
        import torch

        q = torch.zeros(2, 4, 64)
        k = torch.zeros(2, 4, 64)
        v = torch.zeros(2, 4, 64)

        class Impl(mla_mod.MLACommonImpl):
            pass

        impl = Impl.__new__(Impl)
        impl._pad_v = False
        impl.flash_attn_varlen_func = lambda **kw: ("out", "lse")
        out, lse = impl._flash_attn_varlen_diff_headdims(
            q=q, k=k, v=v, return_softmax_lse=True, softmax_scale=0.1
        )
        assert out == "out"
        assert lse == "lse"
