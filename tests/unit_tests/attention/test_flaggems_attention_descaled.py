# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Encoder-attention descale contract for the FlagGems attention backend."""

from types import SimpleNamespace

import pytest
import torch

from vllm_fl.dispatch.backends.flaggems.impl import attention as attention_module
from vllm_fl.dispatch.backends.flaggems.impl.attention import AttentionFLImpl


def _make_impl():
    impl = object.__new__(AttentionFLImpl)
    impl.kv_cache_dtype = "auto"
    impl.num_kv_heads = 2
    impl.scale = 0.1
    impl.alibi_slopes = None
    impl.sliding_window = (-1, -1)
    impl.logits_soft_cap = 0.0
    impl.vllm_flash_attn_version = 2
    return impl


def _metadata():
    return SimpleNamespace(
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        max_query_len=4,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_encoder_attention_omits_descales_for_fp16_bf16(monkeypatch, dtype):
    captured = {}

    def fake_flash_attn(**kwargs):
        captured.update(kwargs)
        return kwargs["out"]

    monkeypatch.setattr(attention_module, "flash_attn_varlen_func", fake_flash_attn)
    impl = _make_impl()
    query = torch.empty((4, 2, 8), dtype=dtype)
    key = torch.empty((4, 1, 8), dtype=dtype)
    value = torch.empty_like(key)
    output = torch.empty_like(query)
    layer = SimpleNamespace()  # Accessing layer._q_scale would fail this test.

    result = impl._forward_encoder_attention(
        query, key, value, output, _metadata(), layer
    )

    assert result is output
    assert captured["q_descale"] is None
    assert captured["k_descale"] is None
    assert captured["v_descale"] is None


def test_encoder_attention_keeps_descales_for_non_fp16_bf16(monkeypatch):
    captured = {}

    def fake_flash_attn(**kwargs):
        captured.update(kwargs)
        return kwargs["out"]

    monkeypatch.setattr(attention_module, "flash_attn_varlen_func", fake_flash_attn)
    impl = _make_impl()
    query = torch.empty((4, 2, 8), dtype=torch.float32)
    key = torch.empty((4, 1, 8), dtype=torch.float32)
    value = torch.empty_like(key)
    output = torch.empty_like(query)
    layer = SimpleNamespace(
        _q_scale=torch.tensor(1.0),
        _k_scale=torch.tensor(1.0),
        _v_scale=torch.tensor(1.0),
    )

    result = impl._forward_encoder_attention(
        query, key, value, output, _metadata(), layer
    )

    assert result is output
    assert captured["q_descale"].shape == (1, 2)
    assert captured["k_descale"].shape == (1, 2)
    assert captured["v_descale"].shape == (1, 2)
