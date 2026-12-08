import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.iluvatar import paged_attention


def test_importing_paged_attention_does_not_load_backend():
    probe = """
import sys
from vllm_fl.dispatch.backends.vendor.iluvatar import paged_attention

backend_module = 'vllm_fl.dispatch.backends.vendor.iluvatar.iluvatar'
assert backend_module not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", probe],
        env={**os.environ, "VLLM_PLUGINS": ""},
        check=True,
        timeout=60,
    )


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setattr(paged_attention, "_kernels_available", lambda: True)
    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True),
        speculative_config=None,
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1, prefill_context_parallel_size=1
        ),
    )
    selector = SimpleNamespace(
        attn_type="decoder",
        dtype=torch.bfloat16,
        head_size=256,
        kv_cache_dtype="auto",
        has_sink=False,
        use_mm_prefix=False,
        use_non_causal=False,
        use_batch_invariant=False,
        use_kv_connector=False,
        use_per_head_quant_scales=False,
    )
    return config, selector


@pytest.mark.parametrize("head_size", [64, 128, 256])
def test_bf16_decoder_can_use_backend(settings, head_size):
    config, selector = settings
    selector.head_size = head_size
    assert paged_attention.supports_paged_attention(config, selector)


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("attn_type", "encoder"),
        ("dtype", torch.float16),
        ("head_size", 192),
        ("kv_cache_dtype", "int8_per_token_head"),
        ("has_sink", True),
        ("use_mm_prefix", True),
        ("use_non_causal", True),
        ("use_batch_invariant", True),
        ("use_kv_connector", True),
        ("use_per_head_quant_scales", True),
    ],
)
def test_incompatible_attention_keeps_standard_backend(settings, attribute, value):
    config, selector = settings
    setattr(selector, attribute, value)
    assert not paged_attention.supports_paged_attention(config, selector)


def test_is_disabled_for_graph_capture_and_speculative_decoding(settings):
    config, selector = settings
    config.model_config.enforce_eager = False
    assert not paged_attention.supports_paged_attention(config, selector)
    config.model_config.enforce_eager = True
    config.speculative_config = object()
    assert not paged_attention.supports_paged_attention(config, selector)


def test_missing_kernels_keep_standard_backend(settings, monkeypatch):
    monkeypatch.setattr(paged_attention, "_kernels_available", lambda: False)
    assert not paged_attention.supports_paged_attention(*settings)
