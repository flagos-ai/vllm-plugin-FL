# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU coverage tests for the Ascend attention wrapper.

``vllm_fl/dispatch/backends/vendor/ascend/impl/attention.py`` wraps the
native ``torch_npu`` attention kernels.  The NPU operators are external
boundaries; the phase classifiers, metadata builder, backend plumbing and
the parameter/validation logic of the implementation are pure Python and run
unmodified on plain CPU tensors.

The real module is loaded through ``spec_from_file_location`` under a
stubbed ``vllm``/``torch_npu`` graph.  Every stub is installed per test via
``monkeypatch`` so collection time never mutates ``sys.modules``; kernel
calls are replaced by recorders and the expected numeric results are spelled
out by hand in the tests.
"""

import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Generic, TypeVar

import pytest
import torch

_SOURCE = (
    Path(__file__).resolve().parents[4]
    / "vllm_fl/dispatch/backends/vendor/ascend/impl/attention.py"
)
_FQ = "vllm_fl.dispatch.backends.vendor.ascend.impl.attention"
_MASK_FQ = "vllm_fl.dispatch.backends.vendor.ascend.impl.attention_mask"

_ImplT = TypeVar("_ImplT")
_BuilderT = TypeVar("_BuilderT")


class _AttnType:
    DECODER = "decoder"
    ENCODER = "encoder"
    ENCODER_ONLY = "encoder_only"
    ENCODER_DECODER = "encoder_decoder"


class _CGMode:
    FULL_DECODE_ONLY = "full_decode_only"
    NONE = "none"


@dataclass
class _CommonAttentionMetadata:
    """Dataclass base mirroring the vLLM distance the builder reads."""

    num_reqs: int
    num_actual_tokens: int
    query_start_loc_cpu: torch.Tensor
    seq_lens_cpu: torch.Tensor
    block_table_tensor: torch.Tensor
    slot_mapping: torch.Tensor
    max_query_len: int
    causal: bool = True

    def unpadded(self, num_actual_tokens: int, num_actual_reqs: int):
        return _CommonAttentionMetadata(
            num_reqs=num_actual_reqs,
            num_actual_tokens=num_actual_tokens,
            query_start_loc_cpu=self.query_start_loc_cpu[: num_actual_reqs + 1],
            seq_lens_cpu=self.seq_lens_cpu[:num_actual_reqs],
            block_table_tensor=self.block_table_tensor[:num_actual_reqs],
            slot_mapping=self.slot_mapping[:num_actual_tokens],
            max_query_len=self.max_query_len,
            causal=self.causal,
        )


class _AttentionMaskBuilder:
    """Stub mask builder returning distinguishable sentinels per path."""

    def __init__(self, device):
        self.device = device

    def get_attn_mask(self, seq_len, dtype):
        return torch.full((1,), float(seq_len))

    def get_mla_mask(self, dtype):
        return torch.full((1,), 2.0)

    def get_splitfuse_attn_mask(self):
        return torch.full((1,), 3.0)


class _FiaScore:
    """Callable standing in for ``npu_fused_infer_attention_score``."""

    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        heads = kwargs["num_heads"]
        head_size = kwargs["query"].shape[-1]
        out = torch.zeros(
            kwargs["actual_seq_lengths"][-1], heads, head_size, dtype=torch.float32
        )
        return out, None

    def out(self, **kwargs):
        self.calls.append({"out": kwargs})
        return (kwargs["out"],)


def _leaf(modules, name, **attrs):
    parts = name.split(".")
    for length in range(1, len(parts) + 1):
        partial = ".".join(parts[:length])
        if partial not in modules:
            module = types.ModuleType(partial)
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


def _install_graph():
    """Return the stub module graph the attention module imports."""

    modules = {}

    backend = _leaf(modules, "vllm.v1.attention.backend")
    backend.AttentionBackend = type("AttentionBackend", (), {})

    class _AttentionImpl(Generic[_ImplT]):
        pass

    class _AttentionMetadataBuilder(Generic[_BuilderT]):
        def __init__(self, *args, **kwargs):
            pass

    backend.AttentionImpl = _AttentionImpl
    backend.AttentionMetadataBuilder = _AttentionMetadataBuilder
    backend.AttentionType = _AttnType
    backend.AttentionLayer = type("AttentionLayer", (), {})
    backend.CommonAttentionMetadata = _CommonAttentionMetadata
    backend.AttentionCGSupport = type(
        "AttentionCGSupport", (), {"ALWAYS": 1, "UNIFORM_BATCH": 2}
    )

    registry = _leaf(modules, "vllm.v1.attention.backends.registry")
    registry.AttentionBackendEnum = type(
        "AttentionBackendEnum", (), {"CUSTOM": "CUSTOM"}
    )
    registry.register_backend = lambda *a, **k: lambda cls: cls

    _leaf(
        modules,
        "vllm.config",
        CUDAGraphMode=_CGMode,
        VllmConfig=type("VllmConfig", (), {}),
        get_current_vllm_config=lambda: _default_config(),
    )
    _leaf(
        modules,
        "vllm.forward_context",
        get_forward_context=lambda: SimpleNamespace(capturing=False),
    )
    _leaf(modules, "vllm.utils.math_utils", cdiv=lambda a, b: -(-a // b))
    _leaf(
        modules,
        "vllm.utils.torch_utils",
        get_dtype_size=lambda d: torch.empty((), dtype=d).element_size(),
    )
    layout = _leaf(modules, "vllm.v1.kv_cache_layout")
    layout.KVCacheLayout = type(
        "KVCacheLayout", (), {"LBNHC": "LBNHC", "LHBNC": "LHBNC"}
    )

    _leaf(modules, "vllm_fl.compilation.graph", weak_ref_tensors=lambda t: ("weak", t))
    _leaf(
        modules,
        "vllm_fl.compilation.graph_params",
        get_graph_params=lambda: SimpleNamespace(),
    )
    _leaf(
        modules,
        "vllm_fl.kv_cache.ascend.hybrid",
        uses_dense_hybrid_cache=lambda config: False,
    )
    _leaf(
        modules,
        "flag_gems.fused.reshape_and_cache_flash",
        reshape_and_cache_flash=lambda *a, **k: None,
    )

    mask_mod = _leaf(modules, _MASK_FQ)
    mask_mod.AttentionMaskBuilder = _AttentionMaskBuilder

    npu = types.ModuleType("torch_npu")
    npu._npu_reshape_and_cache = lambda **kwargs: None
    npu._npu_paged_attention = lambda **kwargs: None
    npu._npu_paged_attention_get_workspace = lambda **kwargs: torch.empty(0)
    npu._npu_fused_infer_attention_score_get_max_workspace = lambda **kwargs: (
        torch.empty(0)
    )
    npu.npu_fusion_attention = lambda **kwargs: (torch.zeros(1), None)
    npu.npu_fused_infer_attention_score = _FiaScore()
    modules["torch_npu"] = npu

    return modules, npu


def _default_config(**overrides):
    model_config = SimpleNamespace(
        max_model_len=2048,
        runner_type="generate",
        use_mla=False,
        hf_text_config=SimpleNamespace(),
    )
    config = SimpleNamespace(
        model_config=model_config,
        speculative_config=None,
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
        compilation_config=SimpleNamespace(cudagraph_mode=None),
        additional_config=None,
        quant_config=None,
        use_v2_model_runner=False,
    )
    for key, value in overrides.items():
        if key == "runner_type":
            model_config.runner_type = value
        elif key == "use_mla":
            model_config.use_mla = value
        else:
            setattr(config, key, value)
    return config


@pytest.fixture
def attn(monkeypatch):
    """Load the real Ascend attention module under a stubbed graph."""
    modules, npu = _install_graph()
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location(_FQ, _SOURCE)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _FQ, module)
    spec.loader.exec_module(module)
    module._npu_stub = npu
    return module


def _builder(attn, config=None):
    config = config or _default_config()
    return attn.AscendAttentionMetadataBuilder(None, [], config, torch.device("cpu"))


def _impl(attn, monkeypatch, config=None, **overrides):
    config = config or _default_config()
    monkeypatch.setattr(attn, "get_current_vllm_config", lambda: config)
    kwargs = dict(
        num_heads=4,
        head_size=8,
        scale=0.5,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        logits_soft_cap=None,
        attn_type=attn.AttentionType.DECODER,
        kv_sharing_target_layer_name=None,
    )
    kwargs.update(overrides)
    return attn.AscendAttentionBackendImpl(**kwargs)


def _common(
    attn,
    num_reqs,
    qsl,
    seq,
    num_actual=None,
    block=None,
    attn_state=None,
    max_query_len=1,
    causal=True,
):
    qsl_t = torch.tensor(qsl, dtype=torch.int32)
    if num_actual is None:
        num_actual = int(qsl_t[-1])
    meta = SimpleNamespace(
        num_reqs=num_reqs,
        num_actual_tokens=num_actual,
        query_start_loc_cpu=qsl_t,
        _seq_lens_cpu=torch.tensor(seq, dtype=torch.int32),
        block_table_tensor=block,
        slot_mapping=torch.arange(num_actual, dtype=torch.int32),
        max_query_len=max_query_len,
        attn_state=attn_state
        if attn_state is not None
        else attn.AscendAttentionState.DecodeOnly,
        causal=causal,
    )
    return meta


def _no_pin(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: self)


class TestModuleSurface:
    def test_is_torch_npu_available(self, attn):
        assert attn.is_torch_npu_available() is True

    def test_attention_state_values(self, attn):
        state = attn.AscendAttentionState
        assert state.PrefillNoCache.value == 0
        assert state.PrefillCacheHit.value == 1
        assert state.DecodeOnly.value == 2
        assert state.ChunkedPrefill.value == 3
        assert state.SpecDecoding.value == 4


class TestUsingPagedAttention:
    def test_speculative_disables(self, attn):
        config = SimpleNamespace(
            speculative_config=SimpleNamespace(),
            compilation_config=SimpleNamespace(cudagraph_mode=_CGMode.FULL_DECODE_ONLY),
            additional_config={"pa_shape_list": [4]},
        )
        assert attn.using_paged_attention(4, config) is False

    def test_large_head_forces_paged(self, attn):
        config = SimpleNamespace(
            speculative_config=None,
            compilation_config=SimpleNamespace(cudagraph_mode=_CGMode.NONE),
            additional_config=None,
        )
        assert attn.using_paged_attention(1, config, head_size=512) is True

    def test_requires_full_decode_graph(self, attn):
        config = SimpleNamespace(
            speculative_config=None,
            compilation_config=SimpleNamespace(cudagraph_mode=_CGMode.NONE),
            additional_config={"pa_shape_list": [4]},
        )
        assert attn.using_paged_attention(4, config) is False

    def test_default_shape_list_empty(self, attn):
        config = SimpleNamespace(
            speculative_config=None,
            compilation_config=SimpleNamespace(cudagraph_mode=_CGMode.FULL_DECODE_ONLY),
            additional_config=None,
        )
        assert attn.using_paged_attention(4, config) is False

    def test_shape_in_list(self, attn):
        config = SimpleNamespace(
            speculative_config=None,
            compilation_config=SimpleNamespace(cudagraph_mode=_CGMode.FULL_DECODE_ONLY),
            additional_config={"pa_shape_list": (2, 4, 8)},
        )
        assert attn.using_paged_attention(4, config) is True

    def test_shape_not_in_list(self, attn):
        config = SimpleNamespace(
            speculative_config=None,
            compilation_config=SimpleNamespace(cudagraph_mode=_CGMode.FULL_DECODE_ONLY),
            additional_config={"pa_shape_list": [2, 8]},
        )
        assert attn.using_paged_attention(4, config) is False

    def test_bool_entry_rejected(self, attn):
        config = SimpleNamespace(
            speculative_config=None,
            compilation_config=SimpleNamespace(cudagraph_mode=_CGMode.FULL_DECODE_ONLY),
            additional_config={"pa_shape_list": [True]},
        )
        with pytest.raises(TypeError):
            attn.using_paged_attention(1, config)

    def test_non_sequence_rejected(self, attn):
        config = SimpleNamespace(
            speculative_config=None,
            compilation_config=SimpleNamespace(cudagraph_mode=_CGMode.FULL_DECODE_ONLY),
            additional_config={"pa_shape_list": 4},
        )
        with pytest.raises(TypeError):
            attn.using_paged_attention(1, config)


class TestClassifyState:
    def _classify(self, attn, computed, scheduled, valid, chunked=False, method=None):
        return attn.classify_ascend_attention_state(
            computed, scheduled, valid, chunked, method
        )

    def test_no_computed_is_prefill_no_cache(self, attn):
        state = self._classify(attn, [0, 0], [5, 5], [5, 5])
        assert state is attn.AscendAttentionState.PrefillNoCache

    def test_uniform_decode(self, attn):
        state = self._classify(attn, [5, 6], [1, 1], [2, 2])
        assert state is attn.AscendAttentionState.DecodeOnly

    def test_uniform_decode_mtp(self, attn):
        state = self._classify(attn, [5, 6], [1, 1], [2, 2], method="mtp")
        assert state is attn.AscendAttentionState.SpecDecoding

    def test_single_valid_token_mtp(self, attn):
        state = self._classify(attn, [5, 6], [3, 3], [1, 1], method="mtp")
        assert state is attn.AscendAttentionState.SpecDecoding

    def test_single_valid_token_non_mtp(self, attn):
        state = self._classify(attn, [5, 6], [3, 3], [1, 1], method="eagle")
        assert state is attn.AscendAttentionState.ChunkedPrefill

    def test_chunked_prefill(self, attn):
        state = self._classify(attn, [5], [4], [2], chunked=True)
        assert state is attn.AscendAttentionState.ChunkedPrefill

    def test_prefill_cache_hit(self, attn):
        state = self._classify(attn, [5], [4], [2], chunked=False)
        assert state is attn.AscendAttentionState.PrefillCacheHit


class TestV2Helpers:
    def test_v2_state_uses_device_lengths(self, attn):
        meta = SimpleNamespace(num_reqs=2, query_start_loc_cpu=torch.tensor([0, 1, 3]))
        seq_lens = torch.tensor([1, 3])
        state = attn.get_ascend_v2_attention_state(
            meta, seq_lens, enable_chunked_prefill=False, speculative_method=None
        )
        assert state is attn.AscendAttentionState.PrefillCacheHit

    def test_v2_state_skips_empty_padded_rows(self, attn):
        meta = SimpleNamespace(
            num_reqs=3, query_start_loc_cpu=torch.tensor([0, 1, 1, 2])
        )
        seq_lens = torch.tensor([1, 0, 2])
        state = attn.get_ascend_v2_attention_state(
            meta, seq_lens, enable_chunked_prefill=False, speculative_method=None
        )
        assert state is attn.AscendAttentionState.DecodeOnly

    def test_pad_noop(self, attn):
        meta = SimpleNamespace(num_reqs=2, num_actual_tokens=2)
        qsl = torch.tensor([0, 1, 2])
        seq = torch.tensor([5, 6])
        out_qsl, out_seq = attn.pad_ascend_v2_decode_metadata(meta, qsl, seq)
        assert out_qsl.tolist() == [0, 1, 2]
        assert out_seq.tolist() == [5, 6]

    def test_pad_trailing_empty_requests(self, attn):
        meta = SimpleNamespace(num_reqs=3, num_actual_tokens=3)
        qsl = torch.tensor([0, 1, 2, 2])
        seq = torch.tensor([5, 6, 0])
        out_qsl, out_seq = attn.pad_ascend_v2_decode_metadata(meta, qsl, seq)
        assert out_qsl.tolist() == [0, 1, 2, 3]
        assert out_seq.tolist() == [5, 6, 1]

    def test_pad_rejects_multi_token_active(self, attn):
        meta = SimpleNamespace(num_reqs=2, num_actual_tokens=3)
        qsl = torch.tensor([0, 2, 2])
        seq = torch.tensor([5, 0])
        with pytest.raises(ValueError):
            attn.pad_ascend_v2_decode_metadata(meta, qsl, seq)

    def test_dummy_mixed_batch_unsupported(self, attn):
        with pytest.raises(NotImplementedError):
            attn.get_ascend_dummy_attention_state(create_mixed_batch=True)

    def test_dummy_mtp_mla(self, attn):
        state = attn.get_ascend_dummy_attention_state(
            speculative_method="mtp", use_mla=True
        )
        assert state is attn.AscendAttentionState.SpecDecoding

    def test_dummy_mtp_non_mla(self, attn):
        state = attn.get_ascend_dummy_attention_state(
            speculative_method="mtp", use_mla=False
        )
        assert state is attn.AscendAttentionState.ChunkedPrefill

    def test_dummy_default(self, attn):
        state = attn.get_ascend_dummy_attention_state()
        assert state is attn.AscendAttentionState.DecodeOnly


class TestCommonMetadataUnpadded:
    def _meta(self, attn):
        return attn.AscendCommonAttentionMetadata(
            num_reqs=3,
            num_actual_tokens=6,
            query_start_loc_cpu=torch.tensor([0, 1, 3, 6]),
            seq_lens_cpu=torch.tensor([5, 6, 7]),
            block_table_tensor=torch.zeros(3, 2, dtype=torch.int32),
            slot_mapping=torch.arange(6, dtype=torch.int32),
            max_query_len=3,
            causal=False,
            attn_state=attn.AscendAttentionState.PrefillCacheHit,
            _seq_lens_cpu=torch.tensor([5, 6, 7]),
            _num_computed_tokens_cpu=torch.tensor([4, 3, 1]),
        )

    def test_trims_cpu_views(self, attn):
        out = self._meta(attn).unpadded(2, 2)
        assert isinstance(out, attn.AscendCommonAttentionMetadata)
        assert out.num_reqs == 2
        assert out.num_actual_tokens == 2
        assert out.attn_state is attn.AscendAttentionState.PrefillCacheHit
        assert out._seq_lens_cpu.tolist() == [5, 6]
        assert out._num_computed_tokens_cpu.tolist() == [4, 3]

    def test_none_cpu_views_preserved(self, attn):
        meta = attn.AscendCommonAttentionMetadata(
            num_reqs=2,
            num_actual_tokens=2,
            query_start_loc_cpu=torch.tensor([0, 1, 2]),
            seq_lens_cpu=torch.tensor([3, 4]),
            block_table_tensor=torch.zeros(2, 1, dtype=torch.int32),
            slot_mapping=torch.arange(2, dtype=torch.int32),
            max_query_len=1,
        )
        out = meta.unpadded(2, 2)
        assert out._seq_lens_cpu is None
        assert out._num_computed_tokens_cpu is None


class TestMetadataBuilder:
    def test_init_without_speculative(self, attn):
        config = _default_config()
        builder = _builder(attn, config)
        assert builder.decode_threshold == 1
        assert builder.chunked_prefill_enabled is False
        assert builder.max_num_blocks_per_req == 16

    def test_init_with_speculative_and_chunked(self, attn):
        config = _default_config(
            speculative_config=SimpleNamespace(num_speculative_tokens=3),
            scheduler_config=SimpleNamespace(enable_chunked_prefill=True),
        )
        builder = _builder(attn, config)
        assert builder.decode_threshold == 4
        assert builder.chunked_prefill_enabled is True

    def test_mask_builder_cached_per_device(self, attn):
        builder = _builder(attn)
        first = builder._get_mask_builder()
        second = builder._get_mask_builder()
        assert first is second
        builder.__class__._mask_builder_device = torch.device("cuda")
        third = builder._get_mask_builder()
        assert third is not first

    def test_mask_pooling(self, attn):
        builder = _builder(attn, _default_config(runner_type="pooling"))
        mask = builder._make_attention_mask(attn.AscendAttentionState.DecodeOnly)
        assert mask.tolist() == [2048.0]

    def test_mask_mla(self, attn):
        builder = _builder(attn, _default_config(use_mla=True))
        mask = builder._make_attention_mask(attn.AscendAttentionState.DecodeOnly)
        assert mask.tolist() == [2.0]

    def test_mask_default_splitfuse(self, attn):
        builder = _builder(attn)
        mask = builder._make_attention_mask(attn.AscendAttentionState.DecodeOnly)
        assert mask.tolist() == [3.0]

    def test_reorder_batch_and_cascade(self, attn):
        builder = _builder(attn)
        assert builder.reorder_batch(None, None) is False
        assert builder.use_cascade_attention() is False

    def test_split_all_decode_by_max_query_len(self, attn):
        builder = _builder(attn)
        meta = _common(attn, 2, [0, 1, 2], [3, 4], num_actual=2)
        assert builder._split_decodes_and_prefills(meta) == (2, 0, 2, 0)

    def test_split_mixed_batch(self, attn):
        builder = _builder(attn)
        meta = _common(attn, 2, [0, 1, 4], [3, 6], num_actual=4, max_query_len=3)
        assert builder._split_decodes_and_prefills(meta) == (1, 1, 1, 3)

    def test_split_no_prefill_despite_max(self, attn):
        builder = _builder(attn)
        meta = _common(attn, 2, [0, 1, 2], [3, 4], num_actual=2, max_query_len=2)
        assert builder._split_decodes_and_prefills(meta) == (2, 0, 2, 0)

    def test_build_private_cpu_view(self, attn, monkeypatch):
        _no_pin(monkeypatch)
        builder = _builder(attn)
        block = torch.zeros(2, 3, dtype=torch.int32)
        meta = _common(attn, 2, [0, 1, 2], [4, 5], num_actual=2, block=block)
        out = builder.build(0, meta)
        assert out.num_actual_tokens == 2
        assert out.num_decodes == 2
        assert out.seq_lens_list == [4, 5]
        assert out.actual_seq_lengths_q == [1, 2]
        assert out.attn_state is attn.AscendAttentionState.DecodeOnly
        assert out.attn_mask.tolist() == [3.0]
        assert out.causal is True
        assert out.model_runner_type == "generate"

    def test_build_public_cpu_view(self, attn, monkeypatch):
        _no_pin(monkeypatch)
        builder = _builder(attn)
        meta = _common(attn, 2, [0, 1, 2], [4, 5], num_actual=2)
        del meta._seq_lens_cpu
        meta.seq_lens_cpu = torch.tensor([4, 5], dtype=torch.int32)
        out = builder.build(0, meta)
        assert out.seq_lens_list == [4, 5]

    def test_build_device_seq_fallback(self, attn, monkeypatch):
        _no_pin(monkeypatch)
        builder = _builder(attn)
        meta = _common(attn, 2, [0, 1, 2], [4, 5], num_actual=2)
        del meta._seq_lens_cpu
        meta.seq_lens = torch.tensor([4, 5], dtype=torch.int32)
        out = builder.build(0, meta)
        assert out.seq_lens_list == [4, 5]

    def test_build_pads_fia_metadata(self, attn, monkeypatch):
        _no_pin(monkeypatch)
        builder = _builder(attn)
        block = torch.zeros(2, 3, dtype=torch.int32)
        meta = _common(attn, 3, [0, 1, 2, 3], [4, 5], num_actual=3, block=block)
        out = builder.build(0, meta)
        assert out.seq_lens_list == [4, 5, 1]
        assert out.block_tables.shape == (3, 3)

    def test_build_requires_state(self, attn, monkeypatch):
        _no_pin(monkeypatch)
        builder = _builder(attn)
        meta = _common(attn, 2, [0, 1, 2], [4, 5], num_actual=2)
        meta.attn_state = None
        with pytest.raises(AssertionError):
            builder.build(0, meta)

    def test_build_v2_derives_state(self, attn, monkeypatch):
        _no_pin(monkeypatch)
        builder = _builder(attn, _default_config(use_v2_model_runner=True))
        meta = _common(attn, 2, [0, 1, 2], [3, 3], num_actual=2)
        meta.attn_state = None
        out = builder.build(0, meta)
        assert out.attn_state is attn.AscendAttentionState.DecodeOnly

    def test_graph_capture_decode_only(self, attn, monkeypatch):
        _no_pin(monkeypatch)
        builder = _builder(attn)
        meta = _common(attn, 2, [0, 1, 2], [4, 5], num_actual=2)
        out = builder.build_for_cudagraph_capture(meta)
        assert out.attn_state is attn.AscendAttentionState.DecodeOnly

    def test_graph_capture_other_state_rejected(self, attn):
        builder = _builder(attn)
        meta = _common(attn, 2, [0, 1, 2], [4, 5], num_actual=2)
        with pytest.raises(NotImplementedError):
            builder.build_for_graph_capture(
                meta, attn.AscendAttentionState.ChunkedPrefill
            )


class TestBackendSurface:
    def test_name_and_wiring(self, attn):
        backend = attn.AscendAttentionBackend
        assert backend.get_name() == "CUSTOM"
        assert backend.get_impl_cls() is attn.AscendAttentionBackendImpl
        assert backend.get_builder_cls() is attn.AscendAttentionMetadataBuilder
        assert backend.accept_output_buffer is True

    def test_kv_cache_shape_and_block_sizes(self, attn):
        shape = attn.AscendAttentionBackend.get_kv_cache_shape(2, 16, 4, 8)
        assert shape == (2, 2, 16, 4, 8)
        assert attn.AscendAttentionBackend.get_supported_kernel_block_sizes() == [128]

    def test_customize_spec(self, attn):
        @dataclass
        class Spec:
            num_kv_heads: int
            head_size: int
            dtype: object
            num_head_slots: int = 0
            state_content_bytes: int = 0

        out = attn.AscendAttentionBackend.customize_spec(Spec(2, 8, torch.float16))
        assert out.num_head_slots == 2
        assert out.state_content_bytes == 32

    def test_swap_blocks(self, attn):
        src = [torch.arange(12).reshape(3, 4), torch.arange(12).reshape(3, 4) + 100]
        dst = [
            torch.zeros(3, 4, dtype=torch.int64),
            torch.zeros(3, 4, dtype=torch.int64),
        ]
        src_to_dst = torch.tensor([[2, 0]])
        attn.AscendAttentionBackend.swap_blocks(src, dst, src_to_dst)
        assert dst[0][0].tolist() == [8, 9, 10, 11]
        assert dst[1][0].tolist() == [108, 109, 110, 111]

    def test_copy_blocks(self, attn):
        kv = torch.stack(
            [
                torch.arange(8).reshape(2, 4),
                torch.arange(8).reshape(2, 4) + 50,
            ]
        )
        src_to_dst = torch.tensor([[1, 0]])
        attn.AscendAttentionBackend.copy_blocks([kv], src_to_dst)
        assert kv[0][0].tolist() == [4, 5, 6, 7]
        assert kv[1][0].tolist() == [54, 55, 56, 57]

    def test_layouts_dense_hybrid(self, attn, monkeypatch):
        hybrid = sys.modules["vllm_fl.kv_cache.ascend.hybrid"]
        monkeypatch.setattr(hybrid, "uses_dense_hybrid_cache", lambda cfg: True)
        monkeypatch.setattr(attn, "get_current_vllm_config", _default_config)
        layouts = attn.AscendAttentionBackend.supported_kv_cache_layouts()
        assert layouts == ("LBNHC",)

    def test_layouts_regular(self, attn, monkeypatch):
        monkeypatch.setattr(attn, "get_current_vllm_config", _default_config)
        layouts = attn.AscendAttentionBackend.supported_kv_cache_layouts()
        assert layouts == ("LHBNC",)


class TestImplInit:
    def test_attribute_capture(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch, sinks=None)
        assert impl.num_heads == 4
        assert impl.head_size == 8
        assert impl.hidden_size == 32
        assert impl.num_kv_heads == 2
        assert impl.num_queries_per_kv == 2
        assert impl.scale == pytest.approx(0.5)
        assert impl.key_cache is None
        assert impl.value_cache is None
        assert impl.sinks is None

    def test_num_kv_heads_none_defaults_to_heads(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch, num_kv_heads=None)
        assert impl.num_kv_heads == 4
        assert impl.num_queries_per_kv == 1

    def test_sinks_from_kwargs(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch, sinks=torch.zeros(4))
        assert torch.equal(impl.sinks, torch.zeros(4))

    def test_alibi_slopes_to_tensor(self, attn, monkeypatch):
        real_tensor = torch.tensor

        def fake_tensor(*args, **kwargs):
            if kwargs.get("device") == "npu":
                kwargs = dict(kwargs)
                kwargs["device"] = "cpu"
            return real_tensor(*args, **kwargs)

        monkeypatch.setattr(torch, "tensor", fake_tensor)
        impl = _impl(attn, monkeypatch, alibi_slopes=[0.5, -0.25])
        assert torch.is_tensor(impl.alibi_slopes)
        assert impl.alibi_slopes.tolist() == [0.5, -0.25]

    def test_weak_ref_tensor_none(self, attn):
        assert attn.AscendAttentionBackendImpl._weak_ref_tensor(None) is None

    def test_weak_ref_tensor_delegates(self, attn, monkeypatch):
        marker = lambda t: ("weak", t)  # noqa: E731
        module = types.ModuleType("vllm_fl.compilation.graph")
        module.weak_ref_tensors = marker
        monkeypatch.setitem(sys.modules, "vllm_fl.compilation.graph", module)
        tensor = torch.zeros(1)
        assert attn.AscendAttentionBackendImpl._weak_ref_tensor(tensor)[1] is tensor


class TestImplFiaParams:
    def _impl_with_cache(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        impl.key_cache = torch.zeros(2, 4, 2, 8)
        impl.value_cache = torch.zeros(2, 4, 2, 8)
        return impl

    def test_prefill_no_cache(self, attn, monkeypatch):
        impl = self._impl_with_cache(attn, monkeypatch)
        meta = SimpleNamespace(
            attn_state=attn.AscendAttentionState.PrefillNoCache,
            actual_seq_lengths_q=[1, 2],
        )
        key = torch.zeros(2, 2, 8)
        value = torch.zeros(2, 2, 8)
        out = impl._get_fia_params(key, value, meta)
        assert out[0] is key
        assert out[1] is value
        assert out[2] == 128
        assert out[3] is None
        assert out[4] == [1, 2]

    def test_prefill_cache_hit(self, attn, monkeypatch):
        impl = self._impl_with_cache(attn, monkeypatch)
        meta = SimpleNamespace(
            attn_state=attn.AscendAttentionState.PrefillCacheHit,
            seq_lens=torch.tensor([3, 4]),
            block_tables=torch.zeros(2, 5, dtype=torch.int32),
            seq_lens_list=[3, 4],
        )
        key, value, block_size, block_table, lens = impl._get_fia_params(
            torch.zeros(2, 2, 8), torch.zeros(2, 2, 8), meta
        )
        assert key.shape == (2, 4, 16)
        assert value.shape == (2, 4, 16)
        assert block_size == 4
        assert block_table.shape == (2, 5)
        assert lens == [3, 4]

    def test_decode_only(self, attn, monkeypatch):
        impl = self._impl_with_cache(attn, monkeypatch)
        meta = SimpleNamespace(
            attn_state=attn.AscendAttentionState.DecodeOnly,
            block_tables=torch.zeros(2, 5, dtype=torch.int32),
            seq_lens_list=[3, 4],
        )
        key, _, block_size, block_table, lens = impl._get_fia_params(
            torch.zeros(2, 2, 8), torch.zeros(2, 2, 8), meta
        )
        assert key.shape == (2, 4, 16)
        assert block_size == 4
        assert block_table.shape == (2, 5)

    def test_chunked_prefill(self, attn, monkeypatch):
        impl = self._impl_with_cache(attn, monkeypatch)
        meta = SimpleNamespace(
            attn_state=attn.AscendAttentionState.ChunkedPrefill,
            block_tables=torch.zeros(1, 5, dtype=torch.int32),
            seq_lens_list=[3],
        )
        key, _, _, _, lens = impl._get_fia_params(
            torch.zeros(1, 2, 8), torch.zeros(1, 2, 8), meta
        )
        assert key.shape == (2, 4, 16)
        assert lens == [3]


class TestReshapeAndCache:
    def test_single_cache_is_noop(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        key = torch.zeros(2, 2, 8)
        value = torch.zeros(2, 2, 8)
        meta = SimpleNamespace(num_actual_tokens=2, slot_mapping=torch.zeros(2))
        out_key, out_value = impl.reshape_and_cache(key, value, (key,), meta)
        assert out_key is key
        assert out_value is value

    def test_contiguous_path_converts_slots(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        calls = []
        monkeypatch.setattr(
            attn._npu_stub, "_npu_reshape_and_cache", lambda **kw: calls.append(kw)
        )
        key_cache = torch.zeros(2, 4, 2, 8)
        value_cache = torch.zeros(2, 4, 2, 8)
        meta = SimpleNamespace(
            num_actual_tokens=2,
            slot_mapping=torch.tensor([1, 2], dtype=torch.int64),
        )
        key = torch.zeros(2, 2, 8)
        value = torch.zeros(2, 2, 8)
        impl.reshape_and_cache(key, value, (key_cache, value_cache), meta)
        assert len(calls) == 1
        assert calls[0]["slot_indices"].dtype is torch.int32

    def test_int32_slots_untouched(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        calls = []
        monkeypatch.setattr(
            attn._npu_stub, "_npu_reshape_and_cache", lambda **kw: calls.append(kw)
        )
        key_cache = torch.zeros(2, 4, 2, 8)
        value_cache = torch.zeros(2, 4, 2, 8)
        slots = torch.tensor([1, 2], dtype=torch.int32)
        meta = SimpleNamespace(num_actual_tokens=2, slot_mapping=slots)
        impl.reshape_and_cache(
            torch.zeros(2, 2, 8),
            torch.zeros(2, 2, 8),
            (key_cache, value_cache),
            meta,
        )
        assert calls[0]["slot_indices"].dtype is torch.int32
        assert calls[0]["slot_indices"].tolist() == [1, 2]

    def test_non_contiguous_uses_flag_gems(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        calls = []
        gem = sys.modules["flag_gems.fused.reshape_and_cache_flash"]
        monkeypatch.setattr(
            gem,
            "reshape_and_cache_flash",
            lambda *a, **k: calls.append((a, k)),
        )
        key_cache = torch.zeros(2, 4, 2, 8).transpose(1, 2)
        value_cache = torch.zeros(2, 4, 2, 8).transpose(1, 2)
        assert not key_cache.is_contiguous()
        meta = SimpleNamespace(num_actual_tokens=2, slot_mapping=torch.tensor([1, 2]))
        impl.reshape_and_cache(
            torch.zeros(2, 2, 8),
            torch.zeros(2, 2, 8),
            (key_cache, value_cache),
            meta,
        )
        assert len(calls) == 1


class TestForwardFusedInfer:
    def test_capture_delegates(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        monkeypatch.setattr(
            attn, "get_forward_context", lambda: SimpleNamespace(capturing=True)
        )
        monkeypatch.setattr(
            impl, "_capture_fused_infer_attention", lambda *a, **k: "captured"
        )
        out = impl.forward_fused_infer_attention(
            torch.zeros(1, 4, 8), None, None, None, None, None
        )
        assert out == "captured"

    def test_prefill_causal_mask(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        monkeypatch.setattr(
            attn, "get_forward_context", lambda: SimpleNamespace(capturing=False)
        )
        meta = SimpleNamespace(
            attn_state=attn.AscendAttentionState.PrefillNoCache,
            actual_seq_lengths_q=[2],
            attn_mask=torch.ones(1),
            causal=True,
        )
        query = torch.zeros(2, 4, 8)
        output = torch.zeros(2, 4, 8)
        impl.forward_fused_infer_attention(
            query, torch.zeros(2, 2, 8), torch.zeros(2, 2, 8), meta, output
        )
        call = attn._npu_stub.npu_fused_infer_attention_score.calls[-1]
        assert call["sparse_mode"] == 3
        assert call["atten_mask"].tolist() == [1.0]
        assert torch.equal(output, torch.zeros(2, 4, 8))

    def test_sliding_window_sparse_mode(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch, sliding_window=4)
        monkeypatch.setattr(
            attn, "get_forward_context", lambda: SimpleNamespace(capturing=False)
        )
        meta = SimpleNamespace(
            attn_state=attn.AscendAttentionState.PrefillNoCache,
            actual_seq_lengths_q=[2],
            attn_mask=torch.ones(1),
            causal=True,
        )
        impl.forward_fused_infer_attention(
            torch.zeros(2, 4, 8),
            torch.zeros(2, 2, 8),
            torch.zeros(2, 2, 8),
            meta,
            torch.zeros(2, 4, 8),
        )
        call = attn._npu_stub.npu_fused_infer_attention_score.calls[-1]
        assert call["sparse_mode"] == 4
        assert call["pre_tokens"] == 4
        assert call["next_tokens"] == 0

    def test_non_causal(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        monkeypatch.setattr(
            attn, "get_forward_context", lambda: SimpleNamespace(capturing=False)
        )
        meta = SimpleNamespace(
            attn_state=attn.AscendAttentionState.PrefillNoCache,
            actual_seq_lengths_q=[2],
            attn_mask=torch.ones(1),
            causal=False,
        )
        impl.forward_fused_infer_attention(
            torch.zeros(2, 4, 8),
            torch.zeros(2, 2, 8),
            torch.zeros(2, 2, 8),
            meta,
            torch.zeros(2, 4, 8),
        )
        call = attn._npu_stub.npu_fused_infer_attention_score.calls[-1]
        assert call["sparse_mode"] == 0
        assert "atten_mask" not in call


class TestGraphCaptureGuards:
    def _impl(self, attn, monkeypatch, **overrides):
        config = _default_config()
        for key, value in overrides.items():
            setattr(config, key, value)
        return _impl(attn, monkeypatch, config=config)

    def test_speculative_rejected(self, attn, monkeypatch):
        impl = self._impl(attn, monkeypatch, speculative_config=SimpleNamespace())
        with pytest.raises(NotImplementedError):
            impl._require_regular_graph_capture(None, None)

    def test_quant_rejected(self, attn, monkeypatch):
        impl = self._impl(attn, monkeypatch, quant_config=SimpleNamespace())
        with pytest.raises(NotImplementedError):
            impl._require_regular_graph_capture(None, None)

    def test_sinks_rejected(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch, sinks=torch.zeros(4))
        with pytest.raises(NotImplementedError):
            impl._require_regular_graph_capture(None, None)

    def test_non_decode_rejected(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        meta = SimpleNamespace(attn_state=attn.AscendAttentionState.ChunkedPrefill)
        with pytest.raises(NotImplementedError):
            impl._require_regular_graph_capture(meta, None)

    def test_missing_layer_name(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        meta = SimpleNamespace(attn_state=attn.AscendAttentionState.DecodeOnly)
        with pytest.raises(RuntimeError):
            impl._require_regular_graph_capture(meta, SimpleNamespace(layer_name=""))

    def test_valid_layer_name(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        meta = SimpleNamespace(attn_state=attn.AscendAttentionState.DecodeOnly)
        layer = SimpleNamespace(layer_name="model.layers.0.attn")
        assert impl._require_regular_graph_capture(meta, layer) == "model.layers.0.attn"


class TestPagedAndEncoder:
    def test_paged_attention_calls_kernel(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        impl.key_cache = torch.zeros(2, 4, 2, 8)
        impl.value_cache = torch.zeros(2, 4, 2, 8)
        calls = []
        monkeypatch.setattr(
            attn._npu_stub, "_npu_paged_attention", lambda **kw: calls.append(kw)
        )
        monkeypatch.setattr(
            attn, "get_forward_context", lambda: SimpleNamespace(capturing=False)
        )
        meta = SimpleNamespace(
            block_tables=torch.zeros(1, 3, dtype=torch.int32),
            seq_lens=torch.tensor([3]),
        )
        output = torch.zeros(1, 4, 8)
        out = impl.forward_paged_attention(torch.zeros(1, 4, 8), meta, output)
        assert out is output
        assert calls[0]["num_heads"] == 4
        assert calls[0]["scale_value"] == pytest.approx(0.5)

    def test_paged_attention_capture_delegates(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        monkeypatch.setattr(
            attn, "get_forward_context", lambda: SimpleNamespace(capturing=True)
        )
        monkeypatch.setattr(
            impl, "_capture_paged_attention", lambda *a, **k: "captured"
        )
        assert impl.forward_paged_attention(None, None, None) == "captured"

    def test_encoder_causal(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        calls = []

        def fake(**kw):
            calls.append(kw)
            return torch.ones(2, 4, 8), None

        monkeypatch.setattr(attn._npu_stub, "npu_fusion_attention", fake)
        meta = SimpleNamespace(
            causal=True, attn_mask=torch.ones(1), actual_seq_lengths_q=[2]
        )
        out = impl._forward_encoder_attention(
            torch.zeros(2, 4, 8),
            torch.zeros(2, 2, 8),
            torch.zeros(2, 2, 8),
            meta,
            torch.zeros(2, 4, 8),
        )
        assert torch.equal(out, torch.ones(2, 4, 8))
        assert calls[0]["sparse_mode"] == 3

    def test_encoder_non_causal(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        calls = []

        def fake(**kw):
            calls.append(kw)
            return torch.ones(2, 4, 8), None

        monkeypatch.setattr(attn._npu_stub, "npu_fusion_attention", fake)
        meta = SimpleNamespace(
            causal=False, attn_mask=torch.ones(1), actual_seq_lengths_q=[2]
        )
        impl._forward_encoder_attention(
            torch.zeros(2, 4, 8),
            torch.zeros(2, 2, 8),
            torch.zeros(2, 2, 8),
            meta,
            torch.zeros(2, 4, 8),
        )
        assert "sparse_mode" not in calls[0]
        assert "atten_mask" not in calls[0]


class TestForwardImplDispatch:
    def test_decode_routes_to_paged(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        monkeypatch.setattr(attn, "using_paged_attention", lambda *a, **k: True)
        monkeypatch.setattr(impl, "forward_paged_attention", lambda *a: "paged")
        meta = SimpleNamespace(attn_state=attn.AscendAttentionState.DecodeOnly)
        out = impl.forward_impl(
            torch.zeros(2, 4, 8), None, None, None, meta, torch.zeros(2, 4, 8)
        )
        assert out == "paged"

    def test_decode_falls_back_to_fia(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        monkeypatch.setattr(attn, "using_paged_attention", lambda *a, **k: False)
        monkeypatch.setattr(impl, "forward_fused_infer_attention", lambda *a: "fia")
        meta = SimpleNamespace(attn_state=attn.AscendAttentionState.DecodeOnly)
        out = impl.forward_impl(
            torch.zeros(2, 4, 8), None, None, None, meta, torch.zeros(2, 4, 8)
        )
        assert out == "fia"

    def test_prefill_routes_to_fia(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        monkeypatch.setattr(impl, "forward_fused_infer_attention", lambda *a: "fia")
        meta = SimpleNamespace(attn_state=attn.AscendAttentionState.PrefillNoCache)
        assert (
            impl.forward_impl(torch.zeros(2, 4, 8), None, None, None, meta, None)
            == "fia"
        )


class TestForward:
    def _layer(self):
        return SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)

    def test_requires_output(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        with pytest.raises(AssertionError):
            impl.forward(self._layer(), None, None, None, None, None)

    def test_output_scale_rejected(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        with pytest.raises(NotImplementedError):
            impl.forward(
                self._layer(),
                torch.zeros(1, 4, 8),
                None,
                None,
                None,
                None,
                output=torch.zeros(1, 4, 8),
                output_scale=torch.ones(1),
            )

    def test_attn_type_rejected(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch, attn_type="cross")
        with pytest.raises(NotImplementedError):
            impl.forward(
                self._layer(),
                torch.zeros(1, 4, 8),
                None,
                None,
                None,
                None,
                output=torch.zeros(1, 4, 8),
            )

    def test_none_metadata_zero_fills(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        output = torch.ones(2, 4, 8)
        out = impl.forward(
            self._layer(),
            torch.zeros(2, 4, 8),
            None,
            None,
            None,
            None,
            output,
        )
        assert torch.equal(out, torch.zeros(2, 4, 8))

    def test_pooling_branch(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        monkeypatch.setattr(
            impl, "_forward_encoder_attention", lambda *a: torch.ones(2, 4, 8)
        )
        output = torch.zeros(2, 4, 8)
        meta = SimpleNamespace(model_runner_type="pooling")
        out = impl.forward(
            self._layer(),
            torch.zeros(2, 4, 8),
            None,
            None,
            (None,),
            meta,
            output,
        )
        assert torch.equal(out, torch.ones(2, 4, 8))

    def test_standard_branch(self, attn, monkeypatch):
        impl = _impl(attn, monkeypatch)
        called = {}

        def fake_impl(*args):
            called["args"] = args
            return "standard"

        monkeypatch.setattr(impl, "forward_impl", fake_impl)
        meta = SimpleNamespace(model_runner_type="generate")
        out = impl.forward(
            self._layer(),
            torch.zeros(2, 4, 8),
            torch.zeros(2, 2, 8),
            torch.zeros(2, 2, 8),
            (None,),
            meta,
            torch.zeros(2, 4, 8),
        )
        assert out == "standard"
        assert "args" in called

    def test_mla_backend_unsupported(self, attn):
        with pytest.raises(NotImplementedError):
            attn.AscendMLABackend()
