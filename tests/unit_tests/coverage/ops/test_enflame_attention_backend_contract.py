# Copyright (c) 2026 BAAI. All rights reserved.

"""Enflame S60 contracts for the GCU flash-attention backend shells.

``vllm_fl/dispatch/backends/vendor/gcu/impl/attention.py`` is the GCU
flash-attention backend.  Its kernel calls and the ``MetadataBuilder``
integration path need a live engine, distributed group and the native
``flash_attn.vllm_flash_attn`` extension, but the enflame unit baseline
leaves the shallow predicates, the metadata assembly and the pure cascade
heuristic uncovered even though they are device independent.  These
contracts pin that real logic with the metadata types the builder actually
returns, without mocking the branches under test.

Vendor scope: enflame-only increment under ``tests/unit_tests/coverage/``.
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

# Vendor-scope gate, following tests/unit_tests/dispatch/test_gcu_fla.py: every
# vendor CI job runs the whole ``tests/unit_tests`` tree on hardware without a
# GCU runtime, so non-enflame platforms must skip this module before its vendor
# import.
_test_platform = os.environ.get("FL_TEST_PLATFORM")
if _test_platform and _test_platform != "enflame":
    pytest.skip("GCU-specific unit tests only run on Enflame", allow_module_level=True)

import vllm.config.vllm as vllm_config_module
from vllm.v1.attention.backend import AttentionType, MultipleOf

from vllm_fl.dispatch.backends.vendor.gcu.impl import attention as gcu_attention
from vllm_fl.dispatch.backends.vendor.gcu.impl.attention import (
    AttentionGCUBackend,
    AttentionGCUImpl,
    AttentionGCUMetadata,
    AttentionGCUMetadataBuilder,
    _get_sliding_window_configs,
    use_cascade_attention,
)


def test_backend_reports_flash_attn_contracts():
    assert AttentionGCUBackend.get_name() == "FLASH_ATTN"
    for attn_type in (
        AttentionType.DECODER,
        AttentionType.ENCODER,
        AttentionType.ENCODER_ONLY,
        AttentionType.ENCODER_DECODER,
    ):
        assert AttentionGCUBackend.supports_attn_type(attn_type)
    assert not AttentionGCUBackend.supports_attn_type("cross")
    assert AttentionGCUBackend.supports_sink()
    assert AttentionGCUBackend.get_impl_cls() is AttentionGCUImpl
    assert AttentionGCUBackend.get_builder_cls() is AttentionGCUMetadataBuilder
    assert AttentionGCUBackend.supports_head_size(128)
    assert not AttentionGCUBackend.supports_head_size(12)
    assert not AttentionGCUBackend.supports_head_size(264)
    for kv_cache_dtype in (None, "auto", "fp8", "fp8_e4m3"):
        assert AttentionGCUBackend.supports_kv_cache_dtype(kv_cache_dtype)
    assert not AttentionGCUBackend.supports_kv_cache_dtype("int8")
    assert (
        AttentionGCUBackend.supports_combination(
            128, torch.float16, None, 16, False, False, False, None
        )
        is None
    )


def _hybrid_config(hybrid, ssm_dtype="bfloat16", cache_dtype="bfloat16"):
    return SimpleNamespace(
        model_config=SimpleNamespace(is_hybrid=hybrid),
        cache_config=SimpleNamespace(
            mamba_ssm_cache_dtype=ssm_dtype, mamba_cache_dtype=cache_dtype
        ),
    )


def test_block_sizes_without_active_config(monkeypatch):
    monkeypatch.setattr(
        vllm_config_module, "get_current_vllm_config_or_none", lambda: None
    )

    assert AttentionGCUBackend.get_supported_kernel_block_sizes() == [MultipleOf(16)]


def test_block_sizes_for_hybrid_float32_mamba(monkeypatch):
    monkeypatch.setattr(
        vllm_config_module,
        "get_current_vllm_config_or_none",
        lambda: _hybrid_config(True, ssm_dtype="float32"),
    )

    assert AttentionGCUBackend.get_supported_kernel_block_sizes() == [16, 32, 64]


def test_block_sizes_for_non_hybrid_model(monkeypatch):
    monkeypatch.setattr(
        vllm_config_module,
        "get_current_vllm_config_or_none",
        lambda: _hybrid_config(False),
    )

    assert AttentionGCUBackend.get_supported_kernel_block_sizes() == [MultipleOf(16)]


def test_cascade_heuristic_early_rejections():
    ones = np.ones(8, dtype=np.int32)
    # Prefix shorter than 256 tokens.
    assert not use_cascade_attention(255, ones, 8, 1, False, False, False, 80, 1)
    # ALiBi, sliding window and local attention disable cascade.
    assert not use_cascade_attention(512, ones, 8, 8, True, False, False, 80, 1)
    assert not use_cascade_attention(512, ones, 8, 8, False, True, False, 80, 1)
    assert not use_cascade_attention(512, ones, 8, 8, False, False, True, 80, 1)
    # Fewer than eight requests.
    assert not use_cascade_attention(
        512, np.ones(4, dtype=np.int32), 8, 8, False, False, False, 80, 1
    )
    # DCP splits disable cascade.
    assert not use_cascade_attention(512, ones, 16, 8, False, False, False, 80, 2)


def test_cascade_heuristic_returns_true_without_flash_decoding():
    # query-per-kv == 1 means plain cascade, which is always preferred here.
    ones = np.ones(8, dtype=np.int32)
    assert use_cascade_attention(512, ones, 8, 8, False, False, False, 80, 1)
    # Flash decoding needs a single query token per request; longer queries
    # also fall back to plain cascade.
    mixed = np.array([1, 2, 1, 1, 1, 1, 1, 1], dtype=np.int32)
    assert use_cascade_attention(512, mixed, 16, 8, False, False, False, 80, 1)


def test_cascade_heuristic_compares_prefix_and_decode_cost():
    ones = np.ones(8, dtype=np.int32)
    # Tiny prefix, two query heads per kv head and a single SM: the cascade
    # stage count stays below the flash-decoding stage count.
    assert use_cascade_attention(256, ones, 2, 1, False, False, False, 1, 1)
    # Many query heads make the cascade more expensive than flash decoding.
    assert not use_cascade_attention(256, ones, 128, 2, False, False, False, 1, 1)


def test_sliding_window_configs_collects_layer_windows(monkeypatch):
    impl = object.__new__(AttentionGCUImpl)
    impl.sliding_window = (4, 0)
    layers = {
        "layer.0": SimpleNamespace(impl=impl),
        "layer.1": SimpleNamespace(impl=impl),
    }
    monkeypatch.setattr(
        gcu_attention, "get_layers_from_vllm_config", lambda config, cls: layers
    )

    assert _get_sliding_window_configs(object()) == {(4, 0)}


def _new_impl(**kwargs):
    arguments = {
        "num_heads": 4,
        "head_size": 16,
        "scale": 0.25,
        "num_kv_heads": 2,
        "alibi_slopes": None,
        "sliding_window": None,
        "kv_cache_dtype": "auto",
    }
    arguments.update(kwargs)
    return AttentionGCUImpl(**arguments)


def test_impl_init_normalizes_window_alibi_and_defaults(monkeypatch):
    monkeypatch.setattr(
        gcu_attention,
        "get_dcp_group",
        lambda: (_ for _ in ()).throw(AssertionError("no dcp")),
    )

    impl = _new_impl(alibi_slopes=[0.1, 0.2], logits_soft_cap=None)

    assert impl.sliding_window == (-1, -1)
    assert impl.num_queries_per_kv == 2
    assert impl.alibi_slopes is not None
    assert impl.alibi_slopes.dtype == torch.float32
    assert impl.logits_soft_cap == 0
    assert impl.vllm_flash_attn_version == 3
    assert impl.supports_quant_query_input is False
    assert impl.dcp_world_size == 1


def test_impl_init_encoder_only_and_decoder_windows(monkeypatch):
    monkeypatch.setattr(
        gcu_attention,
        "get_dcp_group",
        lambda: (_ for _ in ()).throw(AssertionError("no dcp")),
    )

    encoder_only = _new_impl(sliding_window=8, attn_type=AttentionType.ENCODER_ONLY)
    decoder = _new_impl(sliding_window=8, attn_type=AttentionType.DECODER)

    assert encoder_only.sliding_window == (7, 7)
    assert decoder.sliding_window == (7, 0)


def test_impl_init_accepts_quantized_cache_and_sinks(monkeypatch):
    monkeypatch.setattr(
        gcu_attention,
        "get_dcp_group",
        lambda: (_ for _ in ()).throw(AssertionError("no dcp")),
    )
    sinks = torch.zeros(4)

    impl = _new_impl(kv_cache_dtype="fp8_e4m3", sinks=sinks)

    assert impl.kv_cache_dtype == "fp8_e4m3"
    assert impl.sinks is sinks


def _forward_impl():
    impl = object.__new__(AttentionGCUImpl)
    impl.attn_type = AttentionType.DECODER
    impl.head_size = 16
    impl.kv_sharing_target_layer_name = None
    return impl


def test_forward_profiling_run_zero_fills_output():
    impl = _forward_impl()
    output = torch.ones(3, 8)

    returned = impl.forward(
        layer=None,
        query=None,
        key=None,
        value=None,
        kv_cache=None,
        attn_metadata=None,
        output=output,
    )

    assert returned is output
    assert torch.equal(output, torch.zeros(3, 8))


def test_forward_rejects_output_quantization():
    impl = _forward_impl()

    with pytest.raises(NotImplementedError, match="fused output quantization"):
        impl.forward(
            layer=None,
            query=None,
            key=None,
            value=None,
            kv_cache=None,
            attn_metadata=None,
            output=torch.zeros(1, 1),
            output_scale=torch.tensor(1.0),
        )


def test_forward_rejects_non_flash_attn_kv_cache_layout():
    impl = _forward_impl()
    metadata = SimpleNamespace(num_actual_tokens=2)

    with pytest.raises(ValueError, match="KV cache"):
        impl.forward(
            layer=None,
            query=None,
            key=None,
            value=None,
            kv_cache=torch.zeros(1, 1, 4, 8),
            attn_metadata=metadata,
            output=torch.zeros(2, 8),
        )


def test_encoder_forward_rejects_quantized_cache():
    impl = _forward_impl()
    impl.kv_cache_dtype = "fp8_e4m3"

    with pytest.raises(NotImplementedError, match="encoder attention"):
        impl._forward_encoder_attention(
            query=None,
            key=None,
            value=None,
            output=None,
            attn_metadata=None,
            layer=None,
        )


def _make_builder(**overrides):
    builder = AttentionGCUMetadataBuilder.__new__(AttentionGCUMetadataBuilder)
    builder.aot_schedule = False
    builder.aot_sliding_window = None
    builder.use_full_cuda_graph = False
    builder.max_cudagraph_size = None
    builder.max_num_splits = 0
    builder.dcp_world_size = 1
    builder.dcp_rank = 0
    builder.cp_kv_cache_interleave_size = 1
    builder.device = torch.device("cpu")
    builder.cache_config = SimpleNamespace(cache_dtype="auto")
    builder.num_heads_q = 4
    builder.num_heads_kv = 2
    builder.headdim = 16
    builder.block_size = 16
    builder.kv_cache_dtype = torch.float16
    builder.vllm_config = object()
    for name, value in overrides.items():
        setattr(builder, name, value)
    return builder


def _common_metadata(num_reqs=2, num_tokens=5, causal=True):
    return SimpleNamespace(
        num_reqs=num_reqs,
        num_actual_tokens=num_tokens,
        max_query_len=3,
        max_seq_len=8,
        query_start_loc=torch.tensor([0, 2, 5], dtype=torch.int32),
        seq_lens=torch.tensor([4, 6], dtype=torch.int32),
        block_table_tensor=torch.zeros(num_reqs, 2, dtype=torch.int32),
        slot_mapping=torch.arange(num_tokens, dtype=torch.int32),
        causal=causal,
    )


def test_build_without_aot_returns_plain_metadata():
    builder = _make_builder()

    metadata = builder.build(0, _common_metadata())

    assert isinstance(metadata, AttentionGCUMetadata)
    assert metadata.num_actual_tokens == 5
    assert metadata.max_query_len == 3
    assert metadata.use_cascade is False
    assert metadata.common_prefix_len == 0
    assert metadata.scheduler_metadata is None
    assert metadata.max_dcp_context_kv_len == 0
    assert metadata.dcp_context_kv_lens is None
    assert metadata.max_num_splits == 0
    assert metadata.causal is True


def test_build_aot_schedules_with_single_sliding_window(monkeypatch):
    builder = _make_builder(aot_schedule=True)
    recorded = {}

    def fake_schedule(**kwargs):
        recorded.update(kwargs)
        return torch.zeros(4, dtype=torch.int32)

    monkeypatch.setattr(gcu_attention, "get_scheduler_metadata", fake_schedule)
    monkeypatch.setattr(
        gcu_attention, "_get_sliding_window_configs", lambda config: {(4, 4)}
    )

    metadata = builder.build(0, _common_metadata())

    assert builder.aot_sliding_window == (4, 4)
    assert recorded["window_size"] == (4, 4)
    assert recorded["num_heads_q"] == 4
    assert recorded["num_heads_kv"] == 2
    assert recorded["page_size"] == 16
    assert metadata.scheduler_metadata is not None
    assert torch.equal(metadata.scheduler_metadata, torch.zeros(4, dtype=torch.int32))


def test_build_disables_aot_with_mixed_sliding_windows(monkeypatch):
    builder = _make_builder(aot_schedule=True)
    monkeypatch.setattr(
        gcu_attention, "_get_sliding_window_configs", lambda config: {(4, 4), (2, 2)}
    )

    metadata = builder.build(0, _common_metadata())

    assert builder.aot_schedule is False
    assert builder.aot_sliding_window == (-1, -1)
    assert metadata.scheduler_metadata is None


def test_build_copies_scheduler_metadata_into_cudagraph_buffer(monkeypatch):
    buffer = torch.full((16,), -1, dtype=torch.int32)
    builder = _make_builder(
        aot_schedule=True,
        use_full_cuda_graph=True,
        max_cudagraph_size=64,
        max_num_splits=2,
        scheduler_metadata=buffer,
    )
    monkeypatch.setattr(
        gcu_attention,
        "get_scheduler_metadata",
        lambda **kwargs: torch.tensor([1, 2, 3], dtype=torch.int32),
    )
    monkeypatch.setattr(
        gcu_attention, "_get_sliding_window_configs", lambda config: {None}
    )

    metadata = builder.build(0, _common_metadata())

    assert metadata.max_num_splits == 2
    assert metadata.scheduler_metadata.data_ptr() == buffer.data_ptr()
    assert torch.equal(metadata.scheduler_metadata, torch.tensor([1, 2, 3]))
    assert torch.equal(buffer[3:], torch.zeros(13, dtype=torch.int32))


def test_build_dcp_partitions_context_length(monkeypatch):
    builder = _make_builder(
        dcp_world_size=2,
        dcp_rank=0,
        cp_kv_cache_interleave_size=2,
        aot_schedule=True,
        aot_sliding_window=(-1, -1),
    )
    recorded = {}

    def fake_schedule(**kwargs):
        recorded.update(kwargs)
        return torch.zeros(4, dtype=torch.int32)

    monkeypatch.setattr(gcu_attention, "get_scheduler_metadata", fake_schedule)
    monkeypatch.setattr(
        gcu_attention, "get_dcp_local_seq_lens", lambda seq_lens, *args: seq_lens
    )

    metadata = builder.build(0, _common_metadata())

    # max_seq_len=8 over 2 ranks x 2-way interleave: 4 context tokens per rank.
    assert metadata.max_dcp_context_kv_len == 4
    assert metadata.dcp_context_kv_lens is not None
    assert recorded["causal"] is False


def test_build_cascade_metadata(monkeypatch):
    builder = _make_builder()

    def fake_schedule(**kwargs):
        return torch.zeros(4, dtype=torch.int32)

    monkeypatch.setattr(gcu_attention, "get_scheduler_metadata", fake_schedule)
    monkeypatch.setattr(
        gcu_attention, "_get_sliding_window_configs", lambda config: {None}
    )
    builder.aot_schedule = True

    metadata = builder.build(4, _common_metadata())

    assert metadata.use_cascade is True
    assert metadata.common_prefix_len == 4
    assert torch.equal(metadata.cu_prefix_query_lens, torch.tensor([0, 5]))
    assert torch.equal(metadata.prefix_kv_lens, torch.tensor([4]))
    assert torch.equal(metadata.suffix_kv_lens, torch.tensor([0, 2]))


def test_builder_delegates_cascade_heuristic(monkeypatch):
    builder = _make_builder()
    monkeypatch.setattr(
        gcu_attention, "use_cascade_attention", lambda *a, **k: "sentinel"
    )

    assert builder.use_cascade_attention(1, 2, 3) == "sentinel"
