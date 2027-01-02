# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU coverage for the MetaX FA2 DCP context-attention splitter.

``run_split_fa2_dcp_context_attention`` (vllm_fl/dispatch/backends/vendor/
metax/impl/attention/cp_utils.py) is a pure tensor-slicing orchestrator
around an injected ``flash_attn_varlen_func``: it zeroes the shared
context output, allocates a ``-inf`` float32 LSE plane spanning every
query token, then issues one varlen call per decode / prefill segment
with re-based cumulative sequence lengths and sliced block tables.

The module is loaded with ``spec_from_file_location`` under its
production dotted name so coverage attributes the traced lines to
``vllm_fl...cp_utils`` without executing the vendor package ``__init__``
chain (which imports vLLM) and without registering anything in
``sys.modules``. The injected flash function records each call's kwargs
and returns pre-built tensors; assertions pin the sliced ``q`` /
``block_table`` views, the re-based ``cu_seqlens`` windows, and the exact
``dcp_context_out`` / ``context_lse`` layouts on CPU tensors.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[4]
_SOURCE = _ROOT / "vllm_fl/dispatch/backends/vendor/metax/impl/attention/cp_utils.py"
_MODULE_NAME = "vllm_fl.dispatch.backends.vendor.metax.impl.attention.cp_utils"

_NUM_HEADS = 2
_HEAD_DIM = 4
_WORLD = 2
_LSE_ROWS = _NUM_HEADS * _WORLD


@pytest.fixture
def cp_utils():
    """Load cp_utils.py under its production name; no sys.modules entry."""
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, _SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeFlashAttnVarlenFunc:
    """Record kwargs per call and return queued (out, lse) pairs."""

    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def __call__(self, **kwargs):
        out, lse = self.results[len(self.calls)]
        self.calls.append(kwargs)
        return out, lse, None


def _cu(*values):
    return torch.tensor(values, dtype=torch.int32)


def _tokens(count, fill=None):
    """A deterministic [tokens, heads, head_dim] CPU tensor."""
    if fill is None:
        return torch.arange(
            count * _NUM_HEADS * _HEAD_DIM, dtype=torch.float32
        ).reshape(count, _NUM_HEADS, _HEAD_DIM)
    return torch.full((count, _NUM_HEADS, _HEAD_DIM), fill)


def _bundle(**overrides):
    """CPU inputs for 1 decode request (1 token) + 2 prefill requests."""
    values = dict(
        query_across_dcp=_tokens(6),
        key_cache=_tokens(9),
        value_cache=_tokens(9),
        dcp_context_out=torch.full((6, _NUM_HEADS, _HEAD_DIM), 999.0),
        cu_seqlens_q=_cu(0, 1, 4, 6),
        max_seqlen_q=3,
        dcp_context_cu_seqlens_k=_cu(0, 2, 6, 9),
        max_dcp_context_kv_len=6,
        softmax_scale=0.125,
        alibi_slopes=torch.tensor([0.5, -0.5]),
        sliding_window_size=[1, 0],
        block_table=torch.arange(12, dtype=torch.int32).reshape(3, 4),
        softcap=10.0,
        num_heads=_NUM_HEADS,
        dcp_world_size=_WORLD,
        num_decode_reqs=1,
        num_context_prefill_reqs=2,
        num_decode_tokens=1,
        num_context_prefill_tokens=5,
    )
    values.update(overrides)
    return values


def test_decode_and_prefill_segments_share_one_lse_plane(cp_utils):
    """Mixed batch: decode row first, prefill re-based after it."""
    bundle = _bundle()
    decode_out = torch.full((1, _NUM_HEADS, _HEAD_DIM), 7.0)
    decode_lse = torch.full((_LSE_ROWS, 1), 7.0)
    prefill_out = _tokens(5)
    prefill_lse = torch.arange(_LSE_ROWS * 5, dtype=torch.float32).reshape(_LSE_ROWS, 5)
    fake = FakeFlashAttnVarlenFunc(
        [(decode_out, decode_lse), (prefill_out, prefill_lse)]
    )

    context_out, context_lse = cp_utils.run_split_fa2_dcp_context_attention(
        fake, **bundle
    )

    assert len(fake.calls) == 2
    decode_call, prefill_call = fake.calls

    # Decode segment: first token row, decode-only cu_seqlens, table rows.
    assert decode_call["q"].data_ptr() == bundle["query_across_dcp"].data_ptr()
    torch.testing.assert_close(decode_call["q"], bundle["query_across_dcp"][:1])
    assert decode_call["k"] is bundle["key_cache"]
    assert decode_call["v"] is bundle["value_cache"]
    assert torch.equal(decode_call["cu_seqlens_q"], _cu(0, 1))
    assert torch.equal(decode_call["cu_seqlens_k"], _cu(0, 2))
    assert decode_call["max_seqlen_q"] == 1
    assert decode_call["max_seqlen_k"] == 6
    assert decode_call["softmax_scale"] == 0.125
    assert decode_call["causal"] is False
    assert decode_call["alibi_slopes"] is bundle["alibi_slopes"]
    assert decode_call["window_size"] == [1, 0]
    assert decode_call["block_table"].data_ptr() == bundle["block_table"].data_ptr()
    assert torch.equal(decode_call["block_table"], bundle["block_table"][:1])
    assert decode_call["softcap"] == 10.0
    assert decode_call["return_attn_probs"] is True

    # Prefill segment: tokens [1:6], cu_seqlens re-based by decode offset.
    query = bundle["query_across_dcp"]
    assert prefill_call["q"].data_ptr() == query[1:].data_ptr()
    torch.testing.assert_close(prefill_call["q"], query[1:6])
    assert prefill_call["k"] is bundle["key_cache"]
    assert prefill_call["v"] is bundle["value_cache"]
    assert torch.equal(prefill_call["cu_seqlens_q"], _cu(0, 3, 5))
    assert torch.equal(prefill_call["cu_seqlens_k"], _cu(0, 4, 7))
    assert prefill_call["max_seqlen_q"] == 3
    assert prefill_call["max_seqlen_k"] == 6
    assert prefill_call["causal"] is False
    assert prefill_call["alibi_slopes"] is bundle["alibi_slopes"]
    assert prefill_call["window_size"] == [1, 0]
    block_table = bundle["block_table"]
    assert prefill_call["block_table"].data_ptr() == block_table[1:].data_ptr()
    assert torch.equal(prefill_call["block_table"], block_table[1:3])
    assert prefill_call["softcap"] == 10.0
    assert prefill_call["return_attn_probs"] is True

    # Output planes: decoded row, prefill rows, one shared LSE plane.
    assert context_out is bundle["dcp_context_out"]
    torch.testing.assert_close(context_out[:1], decode_out)
    torch.testing.assert_close(context_out[1:6], prefill_out)
    assert context_lse.shape == (_LSE_ROWS, 6)
    assert context_lse.dtype == torch.float32
    assert context_lse.device == query.device
    torch.testing.assert_close(context_lse[:, :1], decode_lse)
    torch.testing.assert_close(context_lse[:, 1:6], prefill_lse)


def test_decode_only_zeroes_tail_and_keeps_lse_neg_inf(cp_utils):
    """No prefill tokens: one call, tail rows zeroed, tail LSE stays -inf."""
    bundle = _bundle(
        query_across_dcp=_tokens(5, fill=3.0),
        dcp_context_out=torch.full((5, _NUM_HEADS, _HEAD_DIM), 999.0),
        cu_seqlens_q=_cu(0, 1, 2),
        dcp_context_cu_seqlens_k=_cu(0, 4, 8),
        num_decode_reqs=2,
        num_context_prefill_reqs=0,
        num_decode_tokens=2,
        num_context_prefill_tokens=0,
    )
    decode_out = _tokens(2)
    decode_lse = torch.arange(_LSE_ROWS * 2, dtype=torch.float32).reshape(_LSE_ROWS, 2)
    fake = FakeFlashAttnVarlenFunc([(decode_out, decode_lse)])

    context_out, context_lse = cp_utils.run_split_fa2_dcp_context_attention(
        fake, **bundle
    )

    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert torch.equal(call["q"], bundle["query_across_dcp"][:2])
    assert torch.equal(call["cu_seqlens_q"], _cu(0, 1, 2))
    assert torch.equal(call["cu_seqlens_k"], _cu(0, 4, 8))
    assert call["max_seqlen_q"] == 1
    assert torch.equal(call["block_table"], bundle["block_table"][:2])

    assert context_out is bundle["dcp_context_out"]
    torch.testing.assert_close(context_out[:2], decode_out)
    torch.testing.assert_close(context_out[2:], torch.zeros(3, _NUM_HEADS, _HEAD_DIM))
    assert context_lse.shape == (_LSE_ROWS, 5)
    torch.testing.assert_close(context_lse[:, :2], decode_lse)
    assert torch.equal(context_lse[:, 2:], torch.full((_LSE_ROWS, 3), -torch.inf))


def test_prefill_only_forwards_absolute_cu_seqlens(cp_utils):
    """No decode tokens: cu_seqlens keep their absolute values."""
    bundle = _bundle(
        query_across_dcp=_tokens(5),
        dcp_context_out=torch.full((5, _NUM_HEADS, _HEAD_DIM), 999.0),
        cu_seqlens_q=_cu(0, 3, 5),
        dcp_context_cu_seqlens_k=_cu(0, 4, 7),
        alibi_slopes=None,
        num_decode_reqs=0,
        num_context_prefill_reqs=2,
        num_decode_tokens=0,
        num_context_prefill_tokens=5,
    )
    prefill_out = _tokens(5) + 100.0
    prefill_lse = torch.arange(_LSE_ROWS * 5, dtype=torch.float32).reshape(_LSE_ROWS, 5)
    fake = FakeFlashAttnVarlenFunc([(prefill_out, prefill_lse)])

    context_out, context_lse = cp_utils.run_split_fa2_dcp_context_attention(
        fake, **bundle
    )

    assert len(fake.calls) == 1
    call = fake.calls[0]
    query = bundle["query_across_dcp"]
    assert call["q"].data_ptr() == query.data_ptr()
    torch.testing.assert_close(call["q"], query)
    assert torch.equal(call["cu_seqlens_q"], _cu(0, 3, 5))
    assert torch.equal(call["cu_seqlens_k"], _cu(0, 4, 7))
    assert call["max_seqlen_q"] == 3
    assert call["alibi_slopes"] is None
    assert torch.equal(call["block_table"], bundle["block_table"][:2])

    assert context_out is bundle["dcp_context_out"]
    torch.testing.assert_close(context_out, prefill_out)
    assert context_lse.shape == (_LSE_ROWS, 5)
    torch.testing.assert_close(context_lse, prefill_lse)


def test_no_tokens_initialises_planes_without_flash_calls(cp_utils):
    """Zero tokens everywhere: pure zero_() / full(-inf) initialisation."""
    bundle = _bundle(
        query_across_dcp=_tokens(3, fill=5.0),
        dcp_context_out=torch.full((3, _NUM_HEADS, _HEAD_DIM), 999.0),
        cu_seqlens_q=_cu(0),
        dcp_context_cu_seqlens_k=_cu(0),
        num_decode_reqs=0,
        num_context_prefill_reqs=0,
        num_decode_tokens=0,
        num_context_prefill_tokens=0,
    )
    fake = FakeFlashAttnVarlenFunc([])

    context_out, context_lse = cp_utils.run_split_fa2_dcp_context_attention(
        fake, **bundle
    )

    assert fake.calls == []
    assert context_out is bundle["dcp_context_out"]
    assert torch.equal(context_out, torch.zeros(3, _NUM_HEADS, _HEAD_DIM))
    assert context_lse.shape == (_LSE_ROWS, 3)
    assert context_lse.dtype == torch.float32
    assert torch.equal(context_lse, torch.full((_LSE_ROWS, 3), -torch.inf))
