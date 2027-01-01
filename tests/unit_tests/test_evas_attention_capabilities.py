# Copyright (c) 2026 BAAI. All rights reserved.
"""CPU contracts for EVAS attention backend capability declarations and selection."""

import pytest
import torch

from vllm.v1.attention.backend import AttentionType, MultipleOf

from vllm_fl.dispatch.backends.vendor.evas import evas
from vllm_fl.dispatch.backends.vendor.evas.impl.attention.attention import (
    EvasAttentionBackend,
    EvasAttentionBackendImpl,
)


def _impl_kwargs(**overrides):
    kwargs = {
        "num_heads": 4,
        "head_size": 128,
        "scale": 128**-0.5,
        "num_kv_heads": 4,
        "alibi_slopes": None,
        "sliding_window": None,
        "kv_cache_dtype": "auto",
        "logits_soft_cap": None,
        "attn_type": AttentionType.DECODER,
        "kv_sharing_target_layer_name": None,
        "sinks": None,
    }
    kwargs.update(overrides)
    return kwargs


def _validate(**overrides):
    kwargs = {
        "head_size": 128,
        "dtype": torch.bfloat16,
        "kv_cache_dtype": "auto",
        "block_size": 128,
        "use_mla": False,
        "has_sink": False,
        "use_sparse": False,
        "use_mm_prefix": False,
        "use_per_head_quant_scales": False,
        "device_capability": None,
        "attn_type": AttentionType.DECODER,
        "has_sliding_window": False,
    }
    kwargs.update(overrides)
    return EvasAttentionBackend.validate_configuration(**kwargs)


def test_supported_attn_types():
    assert EvasAttentionBackend.supports_attn_type(AttentionType.DECODER)
    assert EvasAttentionBackend.supports_attn_type(AttentionType.ENCODER)
    assert EvasAttentionBackend.supports_attn_type(AttentionType.ENCODER_ONLY)
    assert not EvasAttentionBackend.supports_attn_type(AttentionType.ENCODER_DECODER)
    assert not EvasAttentionBackend.supports_attn_type("bogus")


def test_block_size_and_sliding_window_capabilities():
    sizes = EvasAttentionBackend.get_supported_kernel_block_sizes()
    assert len(sizes) == 1
    assert isinstance(sizes[0], MultipleOf)
    assert sizes[0].base == 16
    assert EvasAttentionBackend.supports_block_size(16)
    assert EvasAttentionBackend.supports_block_size(128)
    assert not EvasAttentionBackend.supports_block_size(24)
    assert EvasAttentionBackend.get_preferred_block_size(128) == 128
    assert EvasAttentionBackend.get_preferred_block_size(24) == 16
    assert EvasAttentionBackend.supports_sliding_window()


def test_validate_configuration_reports_unsupported_cases():
    assert _validate(has_sliding_window=True) == []
    block_reasons = _validate(block_size=24)
    assert "block_size not supported" in block_reasons
    type_reasons = _validate(attn_type=AttentionType.ENCODER_DECODER)
    assert any("encoder_decoder" in r.lower() for r in type_reasons)
    sink_reasons = _validate(has_sink=True)
    assert "attention sinks not supported" in sink_reasons
    kv_reasons = _validate(kv_cache_dtype="fp8")
    assert "kv_cache_dtype not supported" in kv_reasons


def test_impl_rejects_unsupported_attention_type():
    with pytest.raises(NotImplementedError, match="not supported by LPU_ATTN"):
        EvasAttentionBackendImpl(
            **_impl_kwargs(attn_type=AttentionType.ENCODER_DECODER)
        )
    for attn_type in (
        AttentionType.DECODER,
        AttentionType.ENCODER,
        AttentionType.ENCODER_ONLY,
    ):
        EvasAttentionBackendImpl(**_impl_kwargs(attn_type=attn_type))


@pytest.fixture
def backend(monkeypatch):
    # The enum-slot registration is covered by its own path; keep this probe
    # isolated from the vLLM registry.
    monkeypatch.setattr(evas, "register_attention_backends", lambda: None)
    return evas.EvasBackend()


def test_gqa_selection_returns_evas_attention(backend):
    path = backend.attention_backend()
    assert path.endswith("attention.EvasAttentionBackend")


def test_mla_selection_is_rejected(backend):
    with pytest.raises(ValueError, match="MLA attention is not supported"):
        backend.attention_backend(use_mla=True)


def test_sparse_without_mla_is_rejected(backend):
    with pytest.raises(ValueError, match="use_sparse"):
        backend.attention_backend(use_sparse=True)
