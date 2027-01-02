# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the Sunrise (PTPU) flash-attention backend.

``vllm_fl/dispatch/backends/vendor/sunrise/impl/attention.py`` imports the
vLLM 0.32 attention plumbing and the Sunrise FlagGems kernels at module
level, so the real source is loaded against a fabricated ``vllm`` /
``flaggems_vllm`` graph (the ``test_sunrise_patch`` loader idiom).  The
``vllm_fl`` package chain keeps the real ``__path__``, so the relative
``.kv_cache`` import resolves to the production module without executing
the package ``__init__`` files.  The cascade kernel is never invoked: only
the pure-numpy policy, the backend capability tables, the metadata builder
and the ``AttentionFLImpl`` dispatch/packing logic are exercised.

Coverage targets, all CPU and deterministic:

* ``use_cascade_attention`` — the prefix/feature/request-count/DCP gates,
  the FlashDecoding detection and both arms of the CTA performance model;
* ``AttentionFLBackend`` — supported block sizes, attn types, KV-cache
  dtype gate, shape/stride-order resolution for every layout, head-size
  gate and the combination diagnostics;
* ``AttentionFLMetadata`` defaults and ``_get_sliding_window_configs``;
* ``AttentionFLMetadataBuilder`` — constructor DCP fallback and full-graph
  sizing, the cascade/DCP/plain ``build`` arms, the AOT sliding-window
  lookup (unique/absent/conflicting configs) and policy delegation;
* ``AttentionFLImpl`` — constructor validation, and ``forward``: the
  output/quantization/profile guards, encoder, legacy and dense KV cache
  updates, KV sharing, the cascade dispatch and the DCP dispatch;
* ``_forward_with_dcp`` — the context/query state merge contract;
* ``cascade_attention`` — the ALiBi/sliding-window preconditions.
"""

import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

_ROOT = Path(__file__).resolve().parents[4]
_SOURCE = _ROOT / "vllm_fl" / "dispatch" / "backends" / "vendor" / "sunrise" / "impl"
_SOURCE = _SOURCE / "attention.py"


def _leaf(name, **attrs):
    """A fabricated leaf module (no ``__path``, no on-disk backing)."""
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _pkg(name, **attrs):
    """A fabricated package with an empty ``__path__``."""
    module = _leaf(name, **attrs)
    module.__path__ = []
    return module


def _cdiv(a, b):
    return -(-a // b)


class _AttentionType:
    DECODER = "DECODER"
    ENCODER = "ENCODER"
    ENCODER_ONLY = "ENCODER_ONLY"
    ENCODER_DECODER = "ENCODER_DECODER"


class _KVCacheLayout:
    LBNHC = "LBNHC"
    LBHNC = "LBHNC"
    BLNHC = "BLNHC"
    BHLNC = "BHLNC"


class _AttentionBackendEnum:
    CUSTOM = "CUSTOM"


def _kernel(name):
    def stub(*args, **kwargs):
        raise AssertionError(f"{name} must be mocked in unit tests")

    return stub


@pytest.fixture
def sunrise(monkeypatch):
    """Load the real sunrise ``impl/attention.py`` under its package path."""
    registrations = []

    class AttentionBackend:
        pass

    class AttentionImpl:
        pass

    class AttentionMetadataBuilder:
        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            self.kv_cache_spec = kv_cache_spec
            self.layer_names = layer_names
            self.vllm_config = vllm_config
            self.device = device

        @classmethod
        def __class_getitem__(cls, item):
            return cls

    class Attention:
        pass

    class AttentionCGSupport:
        UNIFORM_BATCH = "UNIFORM_BATCH"

    def register_backend(backend, path):
        registrations.append((backend, path))

    def cdiv(a, b):
        return _cdiv(a, b)

    def is_quantized_kv_cache(dtype):
        return isinstance(dtype, str) and dtype.startswith("fp8")

    def init_logger(name):
        return logging.getLogger(name)

    def get_current_vllm_config_or_none():
        return None

    def get_layers_from_vllm_config(*args, **kwargs):
        raise AssertionError("tests must patch the layer lookup")

    def get_dcp_group():
        raise AssertionError("DCP is not initialized")

    flaggems = _leaf(
        "flaggems_vllm",
        flash_attn_varlen_func=_kernel("flash_attn_varlen_func"),
        reshape_and_cache_flash=_kernel("reshape_and_cache_flash"),
        reshape_and_cache_flash_strided=_kernel("reshape_and_cache_flash_strided"),
    )
    modules = {
        "vllm": _pkg("vllm"),
        "vllm.envs": _leaf("vllm.envs", VLLM_BATCH_INVARIANT=False),
        "vllm.config": _leaf(
            "vllm.config",
            VllmConfig=type("VllmConfig", (), {}),
            get_current_vllm_config_or_none=get_current_vllm_config_or_none,
            get_layers_from_vllm_config=get_layers_from_vllm_config,
        ),
        "vllm.config.cache": _leaf("vllm.config.cache", CacheDType=str),
        "vllm.distributed": _pkg("vllm.distributed"),
        "vllm.distributed.parallel_state": _leaf(
            "vllm.distributed.parallel_state", get_dcp_group=get_dcp_group
        ),
        "vllm.logger": _leaf("vllm.logger", init_logger=init_logger),
        "vllm.model_executor": _pkg("vllm.model_executor"),
        "vllm.model_executor.layers": _pkg("vllm.model_executor.layers"),
        "vllm.model_executor.layers.attention": _leaf(
            "vllm.model_executor.layers.attention", Attention=Attention
        ),
        "vllm.platforms": _pkg("vllm.platforms"),
        "vllm.platforms.interface": _leaf(
            "vllm.platforms.interface",
            DeviceCapability=type("DeviceCapability", (), {}),
        ),
        "vllm.utils": _pkg("vllm.utils"),
        "vllm.utils.math_utils": _leaf("vllm.utils.math_utils", cdiv=cdiv),
        "vllm.utils.torch_utils": _leaf(
            "vllm.utils.torch_utils", is_quantized_kv_cache=is_quantized_kv_cache
        ),
        "vllm.v1": _pkg("vllm.v1"),
        "vllm.v1.attention": _pkg("vllm.v1.attention"),
        "vllm.v1.attention.backend": _leaf(
            "vllm.v1.attention.backend",
            AttentionBackend=AttentionBackend,
            AttentionCGSupport=AttentionCGSupport,
            AttentionImpl=AttentionImpl,
            AttentionMetadataBuilder=AttentionMetadataBuilder,
            AttentionType=_AttentionType,
            CommonAttentionMetadata=type("CommonAttentionMetadata", (), {}),
            MultipleOf=type("MultipleOf", (), {}),
        ),
        "vllm.v1.attention.backends": _pkg("vllm.v1.attention.backends"),
        "vllm.v1.attention.backends.registry": _leaf(
            "vllm.v1.attention.backends.registry",
            AttentionBackendEnum=_AttentionBackendEnum,
            register_backend=register_backend,
        ),
        "vllm.v1.attention.backends.utils": _leaf(
            "vllm.v1.attention.backends.utils",
            get_dcp_local_seq_lens=_kernel("get_dcp_local_seq_lens"),
        ),
        "vllm.v1.attention.ops": _pkg("vllm.v1.attention.ops"),
        "vllm.v1.attention.ops.dcp": _leaf(
            "vllm.v1.attention.ops.dcp", cp_lse_ag_out_rs=_kernel("cp_lse_ag_out_rs")
        ),
        "vllm.v1.attention.ops.merge_attn_states": _leaf(
            "vllm.v1.attention.ops.merge_attn_states",
            merge_attn_states=_kernel("merge_attn_states"),
        ),
        "vllm.v1.kv_cache_interface": _leaf(
            "vllm.v1.kv_cache_interface",
            AttentionSpec=type("AttentionSpec", (), {}),
            KVCacheLayout=_KVCacheLayout,
            KVCacheSpec=type("KVCacheSpec", (), {}),
        ),
        "flaggems_vllm": flaggems,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    for name, path in (
        ("vllm_fl", _ROOT / "vllm_fl"),
        ("vllm_fl.dispatch", _ROOT / "vllm_fl" / "dispatch"),
        ("vllm_fl.dispatch.backends", _ROOT / "vllm_fl" / "dispatch" / "backends"),
        (
            "vllm_fl.dispatch.backends.vendor",
            _ROOT / "vllm_fl" / "dispatch" / "backends" / "vendor",
        ),
        (
            "vllm_fl.dispatch.backends.vendor.sunrise",
            _ROOT / "vllm_fl" / "dispatch" / "backends" / "vendor" / "sunrise",
        ),
        (
            "vllm_fl.dispatch.backends.vendor.sunrise.impl",
            _ROOT / "vllm_fl" / "dispatch" / "backends" / "vendor" / "sunrise" / "impl",
        ),
    ):
        package = _pkg(name)
        package.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, package)
    spec = importlib.util.spec_from_file_location(
        "vllm_fl.dispatch.backends.vendor.sunrise.impl.attention", _SOURCE
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(
        sys.modules,
        "vllm_fl.dispatch.backends.vendor.sunrise.impl.attention",
        module,
    )
    spec.loader.exec_module(module)
    return SimpleNamespace(
        mod=module,
        registrations=registrations,
        parallel_state=modules["vllm.distributed.parallel_state"],
        config=modules["vllm.config"],
        flaggems=flaggems,
    )


def _lens(n, value=1):
    return np.full(n, value, dtype=np.int64)


def _common_metadata(**overrides):
    meta = {
        "num_reqs": 2,
        "num_actual_tokens": 5,
        "max_query_len": 3,
        "max_seq_len": 23,
        "query_start_loc": torch.tensor([0, 2, 5], dtype=torch.int32),
        "seq_lens": torch.tensor([19, 23], dtype=torch.int32),
        "block_table_tensor": torch.tensor([[0, 3], [0, 2]], dtype=torch.int32),
        "slot_mapping": torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64),
        "causal": True,
    }
    meta.update(overrides)
    return SimpleNamespace(**meta)


def _metadata(**overrides):
    meta = {
        "num_actual_tokens": 5,
        "max_query_len": 3,
        "query_start_loc": torch.tensor([0, 2, 5], dtype=torch.int32),
        "max_seq_len": 23,
        "seq_lens": torch.tensor([19, 23], dtype=torch.int32),
        "block_table": torch.tensor([[0, 3], [0, 2]], dtype=torch.int32),
        "slot_mapping": torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64),
        "use_cascade": False,
        "common_prefix_len": 0,
        "cu_prefix_query_lens": None,
        "prefix_kv_lens": None,
        "suffix_kv_lens": None,
        "scheduler_metadata": None,
        "prefix_scheduler_metadata": None,
        "max_num_splits": 0,
        "causal": True,
        "dcp_context_kv_lens": None,
        "max_dcp_context_kv_len": None,
    }
    meta.update(overrides)
    return SimpleNamespace(**meta)


def _builder_config(full_graph=False, max_capture=8, interleave=4, num_heads=4):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda parallel_config: num_heads
        ),
        parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=interleave),
        cache_config=SimpleNamespace(),
        compilation_config=SimpleNamespace(
            cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: full_graph),
            max_cudagraph_capture_size=max_capture,
        ),
        attention_config=SimpleNamespace(flash_attn_max_num_splits_for_cuda_graph=0),
        scheduler_config=SimpleNamespace(max_num_seqs=8),
    )


def _spec(num_kv_heads=2, head_size=8, block_size=16, dtype=torch.float16):
    return SimpleNamespace(
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        block_size=block_size,
        dtype=dtype,
    )


def _builder(sunrise, **overrides):
    defaults = {
        "kv_cache_spec": _spec(),
        "layer_names": ["attn"],
        "vllm_config": _builder_config(),
        "device": torch.device("cpu"),
    }
    defaults.update(overrides)
    return sunrise.mod.AttentionFLMetadataBuilder(**defaults)


def _impl(sunrise, **overrides):
    kwargs = {
        "num_heads": 4,
        "head_size": 8,
        "scale": 0.125,
        "num_kv_heads": 2,
        "alibi_slopes": None,
        "sliding_window": None,
        "kv_cache_dtype": "auto",
    }
    kwargs.update(overrides)
    impl = sunrise.mod.AttentionFLImpl(**kwargs)
    impl.dcp_world_size = 1
    return impl


def _scales():
    return SimpleNamespace(
        _q_scale=torch.tensor(1.0),
        _k_scale=torch.tensor(2.0),
        _v_scale=torch.tensor(3.0),
    )


# ---------------------------------------------------------------------------
# use_cascade_attention
# ---------------------------------------------------------------------------


class TestUseCascadeAttention:
    """The pure-numpy cascade-attention decision heuristic."""

    def _call(
        self,
        sunrise,
        common_prefix_len=2048,
        query_lens=None,
        num_query_heads=8,
        num_kv_heads=8,
        use_alibi=False,
        use_sliding_window=False,
        use_local_attention=False,
        num_sms=132,
        dcp_world_size=1,
    ):
        if query_lens is None:
            query_lens = _lens(16)
        return sunrise.mod.use_cascade_attention(
            common_prefix_len,
            query_lens,
            num_query_heads,
            num_kv_heads,
            use_alibi,
            use_sliding_window,
            use_local_attention,
            num_sms,
            dcp_world_size,
        )

    def test_short_prefix_rejects(self, sunrise):
        assert self._call(sunrise, common_prefix_len=128) is False

    def test_prefix_boundary_below_threshold_rejects(self, sunrise):
        assert self._call(sunrise, common_prefix_len=255) is False

    def test_prefix_boundary_at_threshold_accepts(self, sunrise):
        assert self._call(sunrise, common_prefix_len=256) is True

    @pytest.mark.parametrize(
        "flag",
        ["use_alibi", "use_sliding_window", "use_local_attention"],
    )
    def test_unsupported_variants_reject(self, sunrise, flag):
        assert self._call(sunrise, **{flag: True}) is False

    def test_too_few_requests_reject(self, sunrise):
        assert self._call(sunrise, query_lens=_lens(4)) is False

    def test_request_boundary_seven_rejects(self, sunrise):
        assert self._call(sunrise, query_lens=_lens(7)) is False

    def test_request_boundary_eight_accepts(self, sunrise):
        assert self._call(sunrise, query_lens=_lens(8)) is True

    def test_dcp_rejects(self, sunrise):
        assert self._call(sunrise, dcp_world_size=2) is False

    def test_equal_heads_decode_disables_flash_decoding(self, sunrise):
        # num_queries_per_kv == 1 turns FlashDecoding off, so cascade wins.
        assert self._call(sunrise, query_lens=_lens(16, 1), num_kv_heads=8) is True

    def test_mixed_length_queries_take_cascade(self, sunrise):
        assert self._call(sunrise, query_lens=np.array([1, 2, 3, 4] * 4)) is True

    def test_abundant_sms_favor_flash_decoding(self, sunrise):
        # GQA decode with many SMs: the cascade wave count is multiplied by
        # the prefix tiles while flash decoding saturates the SMs.
        assert self._call(sunrise, num_kv_heads=2, num_sms=4096) is False

    def test_few_sms_favor_cascade(self, sunrise):
        # Same GQA decode, but one SM: the cascade CTA count stays below the
        # flash-decoding CTA count.
        assert self._call(sunrise, num_kv_heads=2, num_sms=1) is True

    def test_long_prefix_and_wide_batch_take_cascade(self, sunrise):
        assert (
            self._call(
                sunrise,
                common_prefix_len=256,
                query_lens=_lens(8192, 1),
                num_sms=132,
            )
            is True
        )


# ---------------------------------------------------------------------------
# AttentionFLBackend capability tables
# ---------------------------------------------------------------------------


class TestAttentionFLBackend:
    """The backend registration and static capability tables."""

    def test_backend_is_registered_under_custom(self, sunrise):
        (entry,) = sunrise.registrations
        backend, path = entry
        assert backend == sunrise.mod.AttentionBackendEnum.CUSTOM
        assert path.endswith(".AttentionFLBackend")

    def test_backend_flags(self, sunrise):
        backend = sunrise.mod.AttentionFLBackend
        assert backend.forward_includes_kv_cache_update is True
        assert backend.supported_dtypes == [torch.float16, torch.bfloat16]

    def test_kernel_block_sizes_ignore_the_spec(self, sunrise):
        assert sunrise.mod.AttentionFLBackend.get_supported_kernel_block_sizes() == [
            16,
            32,
            64,
        ]
        assert sunrise.mod.AttentionFLBackend.get_supported_kernel_block_sizes(
            _spec()
        ) == [16, 32, 64]

    def test_name_and_builder_wiring(self, sunrise):
        backend = sunrise.mod.AttentionFLBackend
        assert backend.get_name() == "CUSTOM"
        assert backend.get_impl_cls() is sunrise.mod.AttentionFLImpl
        assert backend.get_builder_cls() is sunrise.mod.AttentionFLMetadataBuilder

    @pytest.mark.parametrize(
        "attn_type",
        [
            _AttentionType.DECODER,
            _AttentionType.ENCODER,
            _AttentionType.ENCODER_ONLY,
            _AttentionType.ENCODER_DECODER,
        ],
    )
    def test_supported_attn_types(self, sunrise, attn_type):
        assert sunrise.mod.AttentionFLBackend.supports_attn_type(attn_type) is True

    def test_unknown_attn_type_rejected(self, sunrise):
        assert sunrise.mod.AttentionFLBackend.supports_attn_type("SINK") is False

    def test_sliding_window_and_sink_support(self, sunrise):
        backend = sunrise.mod.AttentionFLBackend
        assert backend.supports_sliding_window() is True
        assert backend.supports_non_causal() is False
        assert backend.supports_sink() is False

    @pytest.mark.parametrize(
        ("dtype", "expected"), [(None, True), ("auto", True), ("fp8", False)]
    )
    def test_kv_cache_dtype_gate(self, sunrise, dtype, expected):
        assert sunrise.mod.AttentionFLBackend.supports_kv_cache_dtype(dtype) is expected

    def test_kv_cache_shape(self, sunrise):
        assert sunrise.mod.AttentionFLBackend.get_kv_cache_shape(2, 16, 4, 8) == (
            2,
            2,
            16,
            4,
            8,
        )

    def test_kv_cache_shape_rejects_partial_blocks(self, sunrise):
        with pytest.raises(ValueError, match="multiple of 16"):
            sunrise.mod.AttentionFLBackend.get_kv_cache_shape(2, 8, 4, 8)

    @pytest.mark.parametrize(
        ("layout", "with_layers", "expected"),
        [
            (_KVCacheLayout.LBNHC, False, (0, 1, 2, 3, 4)),
            (_KVCacheLayout.LBNHC, True, (2, 0, 1, 3, 4, 5)),
            (_KVCacheLayout.LBHNC, False, (0, 1, 3, 2, 4)),
            (_KVCacheLayout.LBHNC, True, (2, 4, 0, 1, 3, 5)),
            (_KVCacheLayout.BLNHC, False, (0, 1, 2, 3, 4)),
            (_KVCacheLayout.BHLNC, False, (0, 1, 3, 2, 4)),
        ],
    )
    def test_stride_order_per_layout(
        self, sunrise, monkeypatch, layout, with_layers, expected
    ):
        config = SimpleNamespace(
            cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: layout)
        )
        monkeypatch.setattr(
            sunrise.mod,
            "get_current_vllm_config_or_none",
            lambda: config,
        )
        order = sunrise.mod.AttentionFLBackend.get_kv_cache_stride_order(with_layers)
        assert order == expected

    def test_stride_order_defaults_to_lbn_hc_without_config(self, sunrise, monkeypatch):
        monkeypatch.setattr(
            sunrise.mod, "get_current_vllm_config_or_none", lambda: None
        )
        assert sunrise.mod.AttentionFLBackend.get_kv_cache_stride_order() == (
            0,
            1,
            2,
            3,
            4,
        )

    def test_stride_order_rejects_unknown_layout(self, sunrise, monkeypatch):
        config = SimpleNamespace(
            cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: "WILD")
        )
        monkeypatch.setattr(
            sunrise.mod, "get_current_vllm_config_or_none", lambda: config
        )
        with pytest.raises(ValueError, match="Unknown cache layout"):
            sunrise.mod.AttentionFLBackend.get_kv_cache_stride_order()

    def test_supported_layouts(self, sunrise):
        assert set(sunrise.mod.AttentionFLBackend.supported_kv_cache_layouts()) == {
            _KVCacheLayout.LBNHC,
            _KVCacheLayout.LBHNC,
            _KVCacheLayout.BLNHC,
            _KVCacheLayout.BHLNC,
        }

    @pytest.mark.parametrize(
        ("head_size", "expected"), [(8, True), (256, True), (12, False), (264, False)]
    )
    def test_head_size_gate(self, sunrise, head_size, expected):
        assert sunrise.mod.AttentionFLBackend.supports_head_size(head_size) is expected

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"has_sink": True}, "attention sinks"),
            ({"use_mla": True}, "MLA and sparse"),
            ({"use_sparse": True}, "MLA and sparse"),
            ({"use_mm_prefix": True}, "partial multimodal"),
            ({}, None),
        ],
    )
    def test_combination_diagnostics(self, sunrise, overrides, match):
        kwargs = {
            "head_size": 8,
            "dtype": torch.float16,
            "kv_cache_dtype": "auto",
            "block_size": 16,
            "use_mla": False,
            "has_sink": False,
            "use_sparse": False,
            "use_mm_prefix": False,
            "device_capability": None,
        }
        kwargs.update(overrides)
        reason = sunrise.mod.AttentionFLBackend.supports_combination(**kwargs)
        if match is None:
            assert reason is None
        else:
            assert match in reason


# ---------------------------------------------------------------------------
# Metadata dataclass and sliding-window lookup
# ---------------------------------------------------------------------------


class TestAttentionFLMetadata:
    def test_optional_fields_default(self, sunrise):
        metadata = sunrise.mod.AttentionFLMetadata(
            5,
            3,
            torch.tensor([0, 2, 5], dtype=torch.int32),
            23,
            torch.tensor([19, 23], dtype=torch.int32),
            torch.zeros((2, 2), dtype=torch.int32),
            torch.zeros(5, dtype=torch.int64),
            False,
            0,
            None,
            None,
            None,
        )
        assert metadata.max_dcp_context_kv_len is None
        assert metadata.dcp_context_kv_lens is None
        assert metadata.scheduler_metadata is None
        assert metadata.prefix_scheduler_metadata is None
        assert metadata.max_num_splits == 0
        assert metadata.causal is True


class TestSlidingWindowConfigs:
    def test_collects_each_layer_window(self, sunrise, monkeypatch):
        impl_a = object.__new__(sunrise.mod.AttentionFLImpl)
        impl_a.sliding_window = (7, 0)
        impl_b = object.__new__(sunrise.mod.AttentionFLImpl)
        impl_b.sliding_window = None
        layers = {"a": SimpleNamespace(impl=impl_a), "b": SimpleNamespace(impl=impl_b)}
        monkeypatch.setattr(
            sunrise.mod, "get_layers_from_vllm_config", lambda config, cls: layers
        )
        configs = sunrise.mod._get_sliding_window_configs(_builder_config())
        assert configs == {(7, 0), None}


# ---------------------------------------------------------------------------
# AttentionFLMetadataBuilder
# ---------------------------------------------------------------------------


class TestMetadataBuilderInit:
    """Constructor wiring and the DCP/full-graph detection."""

    def test_reads_shapes_and_defaults(self, sunrise):
        builder = _builder(sunrise)
        assert builder.num_heads_q == 4
        assert builder.num_heads_kv == 2
        assert builder.kv_cache_dtype is torch.float16
        assert builder.headdim == 8
        assert builder.block_size == 16
        assert builder.max_num_splits == 0
        assert builder.aot_schedule is False
        assert builder.aot_sliding_window is None
        assert builder.dcp_world_size == 1
        assert builder.dcp_rank == 0
        assert builder.cp_kv_cache_interleave_size == 4
        assert builder.use_full_cuda_graph is False

    def test_full_cuda_graph_sizing(self, sunrise):
        builder = _builder(
            sunrise, vllm_config=_builder_config(full_graph=True, max_capture=64)
        )
        assert builder.use_full_cuda_graph is True
        assert builder.max_cudagraph_size == 64

    def test_dcp_group_is_detected(self, sunrise, monkeypatch):
        monkeypatch.setattr(
            sunrise.parallel_state,
            "get_dcp_group",
            lambda: SimpleNamespace(world_size=2, rank_in_group=1),
        )
        builder = _builder(sunrise)
        assert builder.dcp_world_size == 2
        assert builder.dcp_rank == 1


class TestMetadataBuilderBuild:
    """The three metadata arms plus the AOT sliding-window lookup."""

    def test_plain_build_preserves_batch(self, sunrise):
        batch = _common_metadata()
        metadata = _builder(sunrise).build(0, batch)
        assert metadata.num_actual_tokens == 5
        assert metadata.max_query_len == 3
        assert metadata.max_seq_len == 23
        assert metadata.query_start_loc is batch.query_start_loc
        assert metadata.seq_lens is batch.seq_lens
        assert metadata.block_table is batch.block_table_tensor
        assert metadata.slot_mapping is batch.slot_mapping
        assert metadata.causal is True
        assert metadata.use_cascade is False
        assert metadata.common_prefix_len == 0
        assert metadata.cu_prefix_query_lens is None
        assert metadata.prefix_kv_lens is None
        assert metadata.suffix_kv_lens is None
        assert metadata.max_dcp_context_kv_len == 0
        assert metadata.dcp_context_kv_lens is None
        assert metadata.scheduler_metadata is None
        assert metadata.max_num_splits == 0

    def test_cascade_build_splits_shared_prefix(self, sunrise):
        batch = _common_metadata(
            seq_lens=torch.tensor([64, 80], dtype=torch.int32),
            max_seq_len=80,
        )
        metadata = _builder(sunrise).build(32, batch)
        assert metadata.use_cascade is True
        assert metadata.common_prefix_len == 32
        torch.testing.assert_close(
            metadata.cu_prefix_query_lens, torch.tensor([0, 5], dtype=torch.int32)
        )
        torch.testing.assert_close(
            metadata.prefix_kv_lens, torch.tensor([32], dtype=torch.int32)
        )
        torch.testing.assert_close(
            metadata.suffix_kv_lens, torch.tensor([32, 48], dtype=torch.int32)
        )

    def test_dcp_build_shards_context(self, sunrise, monkeypatch):
        monkeypatch.setattr(
            sunrise.parallel_state,
            "get_dcp_group",
            lambda: SimpleNamespace(world_size=2, rank_in_group=0),
        )
        recorded = []

        def fake_local_seq_lens(seq_lens, world_size, rank, interleave):
            recorded.append((seq_lens, world_size, rank, interleave))
            return seq_lens // world_size

        monkeypatch.setattr(sunrise.mod, "get_dcp_local_seq_lens", fake_local_seq_lens)
        metadata = _builder(sunrise).build(0, _common_metadata())
        assert not metadata.use_cascade
        (call,) = recorded
        torch.testing.assert_close(call[0], torch.tensor([17, 20], dtype=torch.int32))
        assert call[1:] == (2, 0, 4)
        torch.testing.assert_close(
            metadata.dcp_context_kv_lens, torch.tensor([8, 10], dtype=torch.int32)
        )
        # ceil(23 / (2 * 4)) * 4
        assert metadata.max_dcp_context_kv_len == 12

    def test_full_graph_build_passes_split_bound(self, sunrise):
        builder = _builder(
            sunrise, vllm_config=_builder_config(full_graph=True, max_capture=16)
        )
        builder.max_num_splits = 3
        metadata = builder.build(0, _common_metadata())
        assert metadata.max_num_splits == 3

    def test_full_graph_build_skips_split_bound_above_capture(self, sunrise):
        builder = _builder(
            sunrise, vllm_config=_builder_config(full_graph=True, max_capture=4)
        )
        builder.max_num_splits = 3
        metadata = builder.build(0, _common_metadata())
        assert metadata.max_num_splits == 0

    def test_aot_build_records_unique_sliding_window(self, sunrise, monkeypatch):
        builder = _builder(sunrise)
        builder.aot_schedule = True
        monkeypatch.setattr(
            sunrise.mod, "_get_sliding_window_configs", lambda config: {(5, 0)}
        )
        builder.build(0, _common_metadata())
        assert builder.aot_sliding_window == (5, 0)
        assert builder.aot_schedule is True

    def test_aot_build_keeps_sentinel_without_window(self, sunrise, monkeypatch):
        builder = _builder(sunrise)
        builder.aot_schedule = True
        monkeypatch.setattr(
            sunrise.mod, "_get_sliding_window_configs", lambda config: {None}
        )
        builder.build(0, _common_metadata())
        assert builder.aot_sliding_window == (-1, -1)

    def test_aot_build_disabled_on_conflicting_windows(self, sunrise, monkeypatch):
        builder = _builder(sunrise)
        builder.aot_schedule = True
        monkeypatch.setattr(
            sunrise.mod,
            "_get_sliding_window_configs",
            lambda config: {(1, 0), (2, 0)},
        )
        builder.build(0, _common_metadata())
        assert builder.aot_schedule is False
        assert builder.aot_sliding_window == (-1, -1)

    def test_aot_lookup_runs_only_on_first_build(self, sunrise, monkeypatch):
        builder = _builder(sunrise)
        builder.aot_schedule = True
        calls = []

        def fake_configs(config):
            calls.append(config)
            return {(5, 0)}

        monkeypatch.setattr(sunrise.mod, "_get_sliding_window_configs", fake_configs)
        builder.build(0, _common_metadata())
        builder.build(0, _common_metadata())
        assert len(calls) == 1

    def test_fast_build_skips_aot_schedule(self, sunrise, monkeypatch):
        builder = _builder(sunrise)
        builder.aot_schedule = True

        def _boom(config):
            raise AssertionError("fast_build must skip the AOT lookup")

        monkeypatch.setattr(sunrise.mod, "_get_sliding_window_configs", _boom)
        builder.build(0, _common_metadata(), fast_build=True)
        assert builder.aot_sliding_window == (-1, -1)

    def test_policy_delegation(self, sunrise, monkeypatch):
        builder = _builder(sunrise)
        calls = []

        def fake_policy(*args, **kwargs):
            calls.append((args, kwargs))
            return "sentinel"

        monkeypatch.setattr(sunrise.mod, "use_cascade_attention", fake_policy)
        result = builder.use_cascade_attention(
            256, _lens(8), 8, 2, False, False, False, 132, 1
        )
        assert result == "sentinel"
        assert calls[0][0][0] == 256


# ---------------------------------------------------------------------------
# AttentionFLImpl constructor
# ---------------------------------------------------------------------------


class TestAttentionFLImplInit:
    def test_attention_sinks_rejected(self, sunrise):
        with pytest.raises(NotImplementedError, match="attention sinks"):
            _impl(sunrise, sinks=torch.zeros(1))

    def test_decoder_sliding_window_bounds(self, sunrise):
        impl = _impl(sunrise, sliding_window=8)
        assert impl.sliding_window == (7, 0)

    def test_encoder_only_sliding_window_bounds(self, sunrise):
        impl = _impl(
            sunrise,
            sliding_window=8,
            attn_type=sunrise.mod.AttentionType.ENCODER_ONLY,
        )
        assert impl.sliding_window == (7, 7)

    def test_no_sliding_window_sentinel(self, sunrise):
        assert _impl(sunrise).sliding_window == (-1, -1)

    def test_alibi_slopes_become_float_tensor(self, sunrise):
        impl = _impl(sunrise, alibi_slopes=[0.5, -0.5])
        assert impl.alibi_slopes.dtype is torch.float32
        torch.testing.assert_close(impl.alibi_slopes, torch.tensor([0.5, -0.5]))

    def test_soft_cap_defaults_to_zero(self, sunrise):
        assert _impl(sunrise).logits_soft_cap == 0

    def test_quantized_kv_cache_rejected(self, sunrise):
        with pytest.raises(NotImplementedError, match="quantization kv-cache"):
            _impl(sunrise, kv_cache_dtype="fp8_e4m3")

    def test_grouped_query_width_and_flags(self, sunrise):
        impl = _impl(sunrise, num_heads=8, num_kv_heads=2)
        assert impl.num_queries_per_kv == 4
        assert impl.vllm_flash_attn_version == 2
        assert impl.supports_quant_query_input is False
        assert impl.batch_invariant_enabled is False
        assert impl.attn_type == sunrise.mod.AttentionType.DECODER


# ---------------------------------------------------------------------------
# AttentionFLImpl.forward
# ---------------------------------------------------------------------------


class TestAttentionFLForwardGuards:
    def test_missing_output_asserts(self, sunrise):
        impl = _impl(sunrise)
        with pytest.raises(AssertionError, match="Output tensor must be provided"):
            impl.forward(
                torch.nn.Identity(),
                torch.ones(1, 4, 8),
                torch.empty(0),
                torch.empty(0),
                torch.empty(0),
                _metadata(),
            )

    @pytest.mark.parametrize("scale_name", ["output_scale", "output_block_scale"])
    def test_fused_output_quantization_rejected(self, sunrise, scale_name):
        impl = _impl(sunrise)
        output = torch.full((1, 4, 8), 9.0)
        with pytest.raises(NotImplementedError, match="fused output quantization"):
            impl.forward(
                torch.nn.Identity(),
                torch.ones(1, 4, 8),
                torch.empty(0),
                torch.empty(0),
                torch.empty(0),
                _metadata(),
                output,
                **{scale_name: torch.ones(())},
            )
        torch.testing.assert_close(output, torch.full_like(output, 9.0))

    def test_profiling_run_zeroes_output(self, sunrise):
        impl = _impl(sunrise)
        query = torch.ones(2, 4, 8)
        output = torch.full_like(query, 9.0)
        result = impl.forward(
            torch.nn.Identity(),
            query,
            torch.empty(0),
            torch.empty(0),
            torch.empty(0),
            None,
            output,
        )
        assert result is output
        torch.testing.assert_close(output, torch.zeros_like(output))


class TestAttentionFLForwardEncoder:
    def test_encoder_forward_is_bidirectional_and_preserves_padding(
        self, sunrise, monkeypatch
    ):
        impl = _impl(sunrise, attn_type=sunrise.mod.AttentionType.ENCODER)
        calls = []

        def fake_flash(**kwargs):
            calls.append(kwargs)
            kwargs["out"].fill_(2.0)

        monkeypatch.setattr(sunrise.mod, "flash_attn_varlen_func", fake_flash)
        query = torch.zeros(6, 4, 8)
        key = torch.zeros(6, 2, 8)
        value = torch.zeros(6, 2, 8)
        output = torch.full_like(query, -1.0)
        metadata = _metadata()

        result = impl.forward(
            _scales(), query, key, value, torch.empty(0), metadata, output
        )

        assert result.shape == (5, 4, 8)
        assert result.data_ptr() == output.data_ptr()
        torch.testing.assert_close(output[:5], torch.full_like(output[:5], 2.0))
        torch.testing.assert_close(output[5:], torch.full_like(output[5:], -1.0))
        (call,) = calls
        assert call["causal"] is False
        assert call["cu_seqlens_q"] is call["cu_seqlens_k"]
        assert call["cu_seqlens_q"] is metadata.query_start_loc
        assert call["max_seqlen_q"] == call["max_seqlen_k"] == 3
        assert call["q"].shape == (5, 4, 8)
        assert call["k"].shape == (5, 2, 8)

    def test_encoder_forward_rejects_fp8_cache(self, sunrise):
        impl = _impl(sunrise, attn_type=sunrise.mod.AttentionType.ENCODER_ONLY)
        impl.kv_cache_dtype = "fp8"
        with pytest.raises(NotImplementedError, match="quantization is not supported"):
            impl.forward(
                _scales(),
                torch.zeros(2, 4, 8),
                torch.zeros(2, 2, 8),
                torch.zeros(2, 2, 8),
                torch.empty(0),
                _metadata(),
                torch.zeros(2, 4, 8),
            )


class TestAttentionFLForwardDecoder:
    def test_legacy_cache_update_and_flash_call(self, sunrise, monkeypatch):
        impl = _impl(sunrise)
        recorded = {}

        def fake_cache(*args):
            recorded["cache_args"] = args

        def fake_flash(**kwargs):
            recorded["flash"] = kwargs

        monkeypatch.setattr(sunrise.mod, "reshape_and_cache_flash", fake_cache)
        monkeypatch.setattr(sunrise.mod, "flash_attn_varlen_func", fake_flash)
        kv_cache = torch.zeros(2, 1, 4, 2, 8)
        query = torch.zeros(5, 4, 8)
        key = torch.zeros(5, 2, 8)
        value = torch.zeros(5, 2, 8)
        output = torch.full_like(query, -1.0)

        result = impl.forward(
            _scales(), query, key, value, kv_cache, _metadata(), output
        )

        assert result is output
        cache_args = recorded["cache_args"]
        assert cache_args[0] is key and cache_args[1] is value
        assert cache_args[5] == "auto"
        torch.testing.assert_close(cache_args[6], torch.tensor(2.0))
        torch.testing.assert_close(cache_args[7], torch.tensor(3.0))
        flash = recorded["flash"]
        assert flash["causal"] is True
        assert flash["q"].shape == (5, 4, 8)
        assert flash["k"].shape == (1, 4, 2, 8)
        assert flash["v"].shape == (1, 4, 2, 8)
        assert flash["max_seqlen_q"] == 3
        assert flash["max_seqlen_k"] == 23
        assert flash["window_size"] == (-1, -1)
        assert flash["softcap"] == 0
        assert flash["num_splits"] == 0
        assert flash["fa_version"] == 2
        torch.testing.assert_close(flash["k_descale"], torch.full((2, 2), 2.0))

    def test_dense_cache_uses_strided_update(self, sunrise, monkeypatch):
        impl = _impl(sunrise)
        recorded = {}

        def fake_strided(*args):
            recorded["strided_args"] = args

        monkeypatch.setattr(
            sunrise.flaggems, "reshape_and_cache_flash_strided", fake_strided
        )
        monkeypatch.setattr(
            sunrise.mod, "reshape_and_cache_flash", _kernel("reshape_and_cache_flash")
        )
        monkeypatch.setattr(
            sunrise.mod, "flash_attn_varlen_func", lambda **kwargs: None
        )
        kv_cache = torch.zeros(2, 2, 4, 16)
        key = torch.zeros(5, 2, 8)
        value = torch.zeros(5, 2, 8)

        impl.forward(
            _scales(),
            torch.zeros(5, 4, 8),
            key,
            value,
            kv_cache,
            _metadata(),
            torch.zeros(5, 4, 8),
        )

        args = recorded["strided_args"]
        assert args[0] is key and args[1] is value
        assert args[2].shape == (2, 4, 2, 8)
        assert args[3].shape == (2, 4, 2, 8)
        assert args[4] is not None

    def test_kv_sharing_skips_cache_update(self, sunrise, monkeypatch):
        impl = _impl(sunrise, kv_sharing_target_layer_name="prev")
        monkeypatch.setattr(
            sunrise.mod,
            "reshape_and_cache_flash",
            _kernel("reshape_and_cache_flash"),
        )
        monkeypatch.setattr(
            sunrise.mod, "flash_attn_varlen_func", lambda **kwargs: None
        )
        impl.forward(
            _scales(),
            torch.zeros(5, 4, 8),
            torch.zeros(5, 2, 8),
            torch.zeros(5, 2, 8),
            torch.zeros(2, 1, 4, 2, 8),
            _metadata(),
            torch.zeros(5, 4, 8),
        )

    def test_missing_kv_skips_cache_update(self, sunrise, monkeypatch):
        impl = _impl(sunrise)
        monkeypatch.setattr(
            sunrise.mod,
            "reshape_and_cache_flash",
            _kernel("reshape_and_cache_flash"),
        )
        monkeypatch.setattr(
            sunrise.mod, "flash_attn_varlen_func", lambda **kwargs: None
        )
        impl.forward(
            _scales(),
            torch.zeros(5, 4, 8),
            None,
            None,
            torch.zeros(2, 1, 4, 2, 8),
            _metadata(),
            torch.zeros(5, 4, 8),
        )

    def test_cascade_dispatch_passes_prefix_metadata(self, sunrise, monkeypatch):
        impl = _impl(sunrise)
        recorded = {}

        def fake_cascade(*args, **kwargs):
            recorded["args"] = args
            recorded["kwargs"] = kwargs

        monkeypatch.setattr(sunrise.mod, "reshape_and_cache_flash", lambda *a: None)
        monkeypatch.setattr(sunrise.mod, "cascade_attention", fake_cascade)
        prefix_query_lens = torch.tensor([0, 5], dtype=torch.int32)
        prefix_kv_lens = torch.tensor([32], dtype=torch.int32)
        suffix_kv_lens = torch.tensor([32, 48], dtype=torch.int32)
        metadata = _metadata(
            use_cascade=True,
            common_prefix_len=32,
            cu_prefix_query_lens=prefix_query_lens,
            prefix_kv_lens=prefix_kv_lens,
            suffix_kv_lens=suffix_kv_lens,
        )
        output = torch.zeros(5, 4, 8)

        result = impl.forward(
            _scales(),
            torch.zeros(5, 4, 8),
            torch.zeros(5, 2, 8),
            torch.zeros(5, 2, 8),
            torch.zeros(2, 1, 4, 2, 8),
            metadata,
            output,
        )

        assert result is output
        assert recorded["args"] is not None
        kwargs = recorded["kwargs"]
        assert kwargs["cu_prefix_query_lens"] is prefix_query_lens
        assert kwargs["prefix_kv_lens"] is prefix_kv_lens
        assert kwargs["suffix_kv_lens"] is suffix_kv_lens
        assert kwargs["common_prefix_len"] == 32
        assert kwargs["max_kv_len"] == 23
        assert kwargs["alibi_slopes"] is None

    def test_dcp_world_size_dispatches_to_dcp_forward(self, sunrise, monkeypatch):
        impl = _impl(sunrise, num_heads=8, num_kv_heads=2)
        impl.dcp_world_size = 2
        recorded = {}

        def fake_dcp(*args, **kwargs):
            recorded["args"] = args
            recorded["kwargs"] = kwargs
            return "dcp-result"

        monkeypatch.setattr(impl, "_forward_with_dcp", fake_dcp, raising=False)
        monkeypatch.setattr(sunrise.mod, "reshape_and_cache_flash", lambda *a: None)
        metadata = _metadata()
        output = torch.zeros(5, 8, 8)

        result = impl.forward(
            _scales(),
            torch.zeros(5, 8, 8),
            torch.zeros(5, 2, 8),
            torch.zeros(5, 2, 8),
            torch.zeros(2, 1, 4, 2, 8),
            metadata,
            output,
        )

        assert result is output
        assert recorded["args"][6] is metadata
        kwargs = recorded["kwargs"]
        assert kwargs["q_descale"].shape == (2, 2)


# ---------------------------------------------------------------------------
# AttentionFLImpl._forward_with_dcp
# ---------------------------------------------------------------------------


class TestForwardWithDcp:
    def test_merges_context_and_query_states(self, sunrise, monkeypatch):
        impl = _impl(sunrise)
        group = SimpleNamespace(
            all_gather=lambda tensor, dim: torch.cat([tensor, tensor], dim=dim)
        )
        monkeypatch.setattr(sunrise.mod, "get_dcp_group", lambda: group)
        flash_calls = []
        cp_calls = []

        def fake_flash(**kwargs):
            flash_calls.append(kwargs)
            q = kwargs["q"]
            return (
                torch.zeros(q.shape[0], q.shape[1], q.shape[2]),
                torch.zeros(q.shape[1], q.shape[0]),
            )

        def fake_cp(attn_out, lse, dcp_group, return_lse=False):
            cp_calls.append((attn_out.shape, lse.shape, return_lse))
            return attn_out[:, : impl.num_heads], lse[:, : impl.num_heads]

        merged = []

        def fake_merge(out, context_out, context_lse, query_out, query_lse):
            merged.append((context_out.shape, query_out.shape))
            out.copy_(context_out + query_out)

        monkeypatch.setattr(sunrise.mod, "flash_attn_varlen_func", fake_flash)
        monkeypatch.setattr(sunrise.mod, "cp_lse_ag_out_rs", fake_cp)
        monkeypatch.setattr(sunrise.mod, "merge_attn_states", fake_merge)
        dcp_context_kv_lens = torch.tensor([8, 10], dtype=torch.int32)
        metadata = _metadata(
            dcp_context_kv_lens=dcp_context_kv_lens,
            max_dcp_context_kv_len=12,
        )
        query = torch.zeros(5, 4, 8)
        output = torch.zeros(5, 4, 8)

        impl._forward_with_dcp(
            query,
            torch.zeros(5, 2, 8),
            torch.zeros(5, 2, 8),
            torch.zeros(2, 4, 2, 8),
            torch.zeros(2, 4, 2, 8),
            output,
            metadata,
        )

        context_call, query_call = flash_calls
        assert context_call["causal"] is False
        assert context_call["q"].shape == (5, 8, 8)
        assert context_call["seqused_k"] is dcp_context_kv_lens
        assert context_call["max_seqlen_k"] == 12
        assert context_call["return_softmax_lse"] is True
        assert query_call["cu_seqlens_k"] is metadata.query_start_loc
        assert query_call["causal"] is metadata.causal
        assert "seqused_k" not in query_call
        (cp_call,) = cp_calls
        assert cp_call[0] == (5, 8, 8)
        assert cp_call[1] == (5, 8)
        assert cp_call[2] is True
        (merge_call,) = merged
        assert merge_call == ((5, 4, 8), (5, 4, 8))


# ---------------------------------------------------------------------------
# cascade_attention preconditions
# ---------------------------------------------------------------------------


class TestCascadeAttentionPreconditions:
    def _call(self, sunrise, **overrides):
        kwargs = {
            "output": torch.zeros(5, 4, 8),
            "query": torch.zeros(5, 4, 8),
            "key_cache": torch.zeros(2, 4, 2, 8),
            "value_cache": torch.zeros(2, 4, 2, 8),
            "cu_query_lens": torch.tensor([0, 5], dtype=torch.int32),
            "max_query_len": 5,
            "cu_prefix_query_lens": torch.tensor([0, 5], dtype=torch.int32),
            "prefix_kv_lens": torch.tensor([32], dtype=torch.int32),
            "suffix_kv_lens": torch.tensor([8], dtype=torch.int32),
            "max_kv_len": 40,
            "softmax_scale": 0.125,
            "alibi_slopes": None,
            "sliding_window": (-1, -1),
            "logits_soft_cap": 0.0,
            "block_table": torch.zeros((1, 3), dtype=torch.int32),
            "common_prefix_len": 32,
            "fa_version": 2,
        }
        kwargs.update(overrides)
        return sunrise.mod.cascade_attention(**kwargs)

    def test_alibi_rejected(self, sunrise):
        with pytest.raises(AssertionError, match="does not support ALiBi"):
            self._call(sunrise, alibi_slopes=torch.zeros(4))

    def test_sliding_window_rejected(self, sunrise):
        with pytest.raises(AssertionError, match="sliding window"):
            self._call(sunrise, sliding_window=(7, 0))
