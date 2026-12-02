# Copyright (c) 2026 BAAI. All rights reserved.

"""PPU MLA support pieces that an empty vLLM build does not provide.

Two gaps are covered here: the ``concat_and_cache_mla`` kernel that normally
lives in ``vllm._C``, and the MLA prefill backend that the platform selector
skips because ``vllm.vllm_flash_attn`` is CUDA-only. These are contract and
validation checks; the kernels themselves run on PPU hardware.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm", reason="vLLM required for the MLA interfaces")
pytest.importorskip(
    "vllm.v1.attention.backends.mla.prefill.base",
    reason="vLLM 0.32 split MLA prefill backend",
)
# ``impl/__init__.py`` imports the FA3 attention module, which needs the PPU
# wheel. Skip on every other vendor so a shared unit run does not fail at
# collection time.
pytest.importorskip("flash_attn_3", reason="PPU FA3 wheel required")

import torch  # noqa: E402

from vllm_fl.dispatch.backends.vendor.thead.impl.mla_prefill import (  # noqa: E402
    TheadMLAPrefillBackend,
)


def _make_prefill_backend(
    *, qk_head_dim: int = 576, v_head_dim: int = 128
) -> tuple[TheadMLAPrefillBackend, dict]:
    """Build a backend without importing the flash_attn_3 wheel."""
    backend = object.__new__(TheadMLAPrefillBackend)
    backend.num_heads = 8
    backend.scale = 0.125
    backend.kv_lora_rank = 512
    backend.qk_nope_head_dim = qk_head_dim - 64
    backend.qk_rope_head_dim = 64
    backend.v_head_dim = v_head_dim
    backend.vllm_config = None
    backend._qk_head_dim = qk_head_dim
    backend._requires_v_padding = v_head_dim != qk_head_dim

    calls: dict = {}

    def fake_varlen(q, k, v, **kwargs):
        calls["q_shape"] = tuple(q.shape)
        calls["v_shape"] = tuple(v.shape)
        calls["kwargs"] = kwargs
        out = torch.zeros(
            q.shape[0], q.shape[1], v.shape[-1], dtype=q.dtype, device="cpu"
        )
        if kwargs.get("return_softmax_lse"):
            return out, torch.zeros(q.shape[0], q.shape[1], dtype=q.dtype)
        return out

    backend._varlen = fake_varlen
    return backend, calls


def test_prefill_supports_deepseek_mla_dimensions():
    from vllm.v1.attention.backends.mla.prefill.base import MLADimensions

    assert TheadMLAPrefillBackend.supports_mla_dimensions(
        MLADimensions(qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128)
    )


def test_prefill_pads_value_to_qk_head_dim():
    backend, calls = _make_prefill_backend()
    backend._prefill_metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        max_query_len=4,
    )
    q = torch.zeros(4, 8, 576)
    k = torch.zeros(4, 8, 576)
    v = torch.zeros(4, 8, 128)

    out = backend.run_prefill_new_tokens(q=q, k=k, v=v, return_softmax_lse=False)

    assert calls["v_shape"] == (4, 8, 576)
    assert tuple(out.shape) == (4, 8, 128)


def test_prefill_new_tokens_is_causal():
    backend, calls = _make_prefill_backend()
    backend._prefill_metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        max_query_len=2,
    )
    backend.run_prefill_new_tokens(
        q=torch.zeros(2, 8, 576),
        k=torch.zeros(2, 8, 576),
        v=torch.zeros(2, 8, 128),
        return_softmax_lse=False,
    )
    assert calls["kwargs"]["causal"] is True


def test_prefill_context_chunk_is_non_causal_and_returns_lse():
    backend, calls = _make_prefill_backend()
    chunk = SimpleNamespace(
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        cu_seq_lens=torch.tensor([0, 6], dtype=torch.int32),
        max_query_len=2,
        max_seq_len=6,
    )

    out, lse = backend.run_prefill_context_chunk(
        chunk,
        q=torch.zeros(2, 8, 576),
        k=torch.zeros(6, 8, 576),
        v=torch.zeros(6, 8, 128),
    )

    assert calls["kwargs"]["causal"] is False
    assert calls["kwargs"]["return_softmax_lse"] is True
    assert tuple(out.shape) == (2, 8, 128)
    assert tuple(lse.shape) == (2, 8)


def test_mla_cache_rejects_quantized_dtype():
    from vllm_fl.dispatch.backends.vendor.thead.impl.mla_cache import (
        concat_and_cache_mla_thead,
    )

    with pytest.raises(NotImplementedError, match="cache dtype"):
        concat_and_cache_mla_thead(
            torch.zeros(1, 512),
            torch.zeros(1, 64),
            torch.zeros(1, 16, 576, dtype=torch.bfloat16),
            torch.zeros(1, dtype=torch.int64),
            "fp8",
            torch.ones(1),
        )


def test_mla_cache_requires_matching_slot_count():
    from vllm_fl.dispatch.backends.vendor.thead.impl.mla_cache import (
        concat_and_cache_mla_thead,
    )

    with pytest.raises(ValueError, match="slot_mapping"):
        concat_and_cache_mla_thead(
            torch.zeros(2, 512),
            torch.zeros(2, 64),
            torch.zeros(1, 16, 576, dtype=torch.bfloat16),
            torch.zeros(1, dtype=torch.int64),
            "auto",
            torch.ones(1),
        )


def test_mla_cache_requires_matching_head_size():
    from vllm_fl.dispatch.backends.vendor.thead.impl.mla_cache import (
        concat_and_cache_mla_thead,
    )

    with pytest.raises(ValueError, match="head size"):
        concat_and_cache_mla_thead(
            torch.zeros(1, 512),
            torch.zeros(1, 64),
            torch.zeros(1, 16, 512, dtype=torch.bfloat16),
            torch.zeros(1, dtype=torch.int64),
            "auto",
            torch.ones(1),
        )
