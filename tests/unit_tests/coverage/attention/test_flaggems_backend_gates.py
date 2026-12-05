# Copyright (c) 2026 BAAI. All rights reserved.
"""AttentionFLBackend capability gates and static contracts on CPU.

The backend's classmethods are pure predicates; drive them directly with
SimpleNamespace configs (the vllm config context is stubbed at the
get_supported_kernel_block_sizes boundary) and assert the capability
table from the production code.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("vllm", reason="requires real vllm")

from vllm.v1.attention.backend import AttentionType  # noqa: E402

from vllm_fl.dispatch.backends.flaggems.impl.attention import (  # noqa: E402
    AttentionFLBackend,
    AttentionFLImpl,
    AttentionFLMetadataBuilder,
)


class TestStaticContracts:
    def test_name_is_custom(self):
        assert AttentionFLBackend.get_name() == "CUSTOM"

    def test_impl_and_builder_classes(self):
        assert AttentionFLBackend.get_impl_cls() is AttentionFLImpl
        assert AttentionFLBackend.get_builder_cls() is AttentionFLMetadataBuilder


class TestCapabilityGates:
    @pytest.mark.parametrize(
        "attn_type,expected",
        [
            (AttentionType.DECODER, True),
            (AttentionType.ENCODER, True),
            (AttentionType.ENCODER_ONLY, True),
            (AttentionType.ENCODER_DECODER, True),
        ],
    )
    def test_supported_attention_types(self, attn_type, expected):
        assert AttentionFLBackend.supports_attn_type(attn_type) is expected

    def test_sink_is_unsupported(self):
        assert AttentionFLBackend.supports_sink() is False

    def test_kv_cache_dtype_accepts_none_and_auto(self):
        assert AttentionFLBackend.supports_kv_cache_dtype(None) is True
        assert AttentionFLBackend.supports_kv_cache_dtype("auto") is True

    @pytest.mark.parametrize("dtype_", ["fp8", "int8", "int4"])
    def test_kv_cache_dtype_rejects_quantized(self, dtype_):
        assert AttentionFLBackend.supports_kv_cache_dtype(dtype_) is False

    @pytest.mark.parametrize(
        "head_size,expected",
        [(8, True), (64, True), (256, True), (72, True), (264, False), (12, False)],
    )
    def test_supported_head_sizes(self, head_size, expected):
        assert AttentionFLBackend.supports_head_size(head_size) is expected


class TestHybridBlockSizes:
    """get_supported_kernel_block_sizes branches over the hybrid cache."""

    def _with_config(self, monkeypatch, is_hybrid, mamba_dtype, mamba_cache_mode):
        fake_config = SimpleNamespace(
            model_config=SimpleNamespace(is_hybrid=is_hybrid),
            cache_config=SimpleNamespace(
                mamba_ssm_cache_dtype=mamba_dtype,
                mamba_cache_dtype=mamba_cache_mode,
            ),
        )
        # The method resolves the config through the module-bound name at
        # call time; patch the production module's import directly.
        monkeypatch.setattr(
            "vllm_fl.dispatch.backends.flaggems.impl.attention.get_current_vllm_config",
            lambda: fake_config,
        )
        return fake_config

    def test_hybrid_fp32_lists_nan_safe_blocks(self, monkeypatch):
        self._with_config(monkeypatch, True, "float32", "none")
        sizes = AttentionFLBackend.get_supported_kernel_block_sizes()
        assert sorted(s for s in sizes if isinstance(s, int)) == [16, 32, 64]

    def test_hybrid_mamba_align_lists_nan_safe_blocks(self, monkeypatch):
        self._with_config(monkeypatch, True, "none", "float32")
        sizes = AttentionFLBackend.get_supported_kernel_block_sizes()
        assert sorted(s for s in sizes if isinstance(s, int)) == [16, 32, 64]

    def test_non_hybrid_requests_alignment_only(self, monkeypatch):
        self._with_config(monkeypatch, False, "none", "none")
        sizes = AttentionFLBackend.get_supported_kernel_block_sizes()
        # A single MultipleOf(16) constraint, no enumerated integers.
        assert all(not isinstance(s, int) for s in sizes)
        assert len(sizes) == 1
