# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import types

import pytest
import torch

from vllm_fl.patches import musa_paged_cross_attention as patch


def _impl(**overrides):
    values = dict(
        attn_type="encoder_decoder",
        head_size=64,
        num_heads=4,
        num_kv_heads=4,
        scale=0.125,
        sinks=None,
        sliding_window=(-1, -1),
        logits_soft_cap=0.0,
        alibi_slopes=None,
        dcp_world_size=1,
        kv_cache_dtype="auto",
    )
    values.update(overrides)
    return types.SimpleNamespace(**values)


def _metadata(*, decode=True, **overrides):
    if decode:
        num_reqs = 4
        values = dict(
            num_actual_tokens=4,
            max_query_len=1,
            max_seq_len=150,
            seq_lens=torch.full((num_reqs,), 150, dtype=torch.int32),
            block_table=torch.zeros((num_reqs, 4), dtype=torch.int32),
            query_start_loc=torch.arange(num_reqs + 1, dtype=torch.int32),
        )
    else:
        num_reqs = 4
        values = dict(
            num_actual_tokens=7,
            max_query_len=4,
            max_seq_len=150,
            seq_lens=torch.full((num_reqs,), 150, dtype=torch.int32),
            block_table=torch.zeros((num_reqs, 4), dtype=torch.int32),
            query_start_loc=torch.tensor([0, 4, 5, 6, 7], dtype=torch.int32),
        )
    values.update(use_cascade=False, causal=False)
    values.update(overrides)
    return types.SimpleNamespace(**values)


def _tensors(metadata):
    total_q = metadata.num_actual_tokens
    query = torch.zeros(total_q, 4, 64, dtype=torch.float16)
    output = torch.empty_like(query)
    kv_cache = torch.zeros(8, 4, 64, 128, dtype=torch.float16)
    return query, kv_cache, output


@pytest.fixture(autouse=True)
def _fake_musa(monkeypatch):
    monkeypatch.setattr(patch, "_tensor_is_musa", lambda tensor: True)


def test_decode_and_mixed_shapes_are_supported():
    decode_meta = _metadata(decode=True)
    q, kv, out = _tensors(decode_meta)
    assert patch._can_use_paged_cross_attention(
        _impl(), decode_meta, q, kv, out, None, None
    )
    assert patch._can_use_paged_cross_attention(
        _impl(sliding_window=None), decode_meta, q, kv, out, None, None
    )
    assert patch._can_use_paged_cross_attention(
        _impl(sliding_window=-1), decode_meta, q, kv, out, None, None
    )

    mixed_meta = _metadata(decode=False)
    q, kv, out = _tensors(mixed_meta)
    assert patch._can_use_paged_cross_attention(
        _impl(), mixed_meta, q, kv, out, None, None
    )


@pytest.mark.parametrize(
    "impl_overrides,meta_overrides,args_kwargs",
    [
        ({"attn_type": "decoder"}, {}, {}),
        ({}, {"causal": True}, {}),
        ({}, {"causal": torch.ones(1, dtype=torch.bool)}, {}),
        ({}, {"use_cascade": True}, {}),
        ({}, {"scheduler_metadata": torch.zeros(1)}, {}),
        ({}, {"max_num_splits": 2}, {}),
        ({}, {"mm_prefix_query_range_tensor": torch.zeros(1)}, {}),
        ({}, {"rswa_prefix_lens": torch.zeros(1)}, {}),
        ({}, {"rswa_window_tensor": torch.zeros(1)}, {}),
        ({}, {"max_query_len": 5}, {}),
        ({"head_size": 96}, {}, {}),
        ({"kv_cache_dtype": "fp8"}, {}, {}),
        ({"sinks": torch.zeros(4)}, {}, {}),
        ({"sliding_window": (1, 1)}, {}, {}),
        ({"sliding_window": (-1, 0)}, {}, {}),
        ({"sliding_window": (None, None)}, {}, {}),
        ({"logits_soft_cap": 1.0}, {}, {}),
        ({"alibi_slopes": torch.zeros(4)}, {}, {}),
        ({"dcp_world_size": 2}, {}, {}),
        ({"num_heads": 5}, {}, {}),
        ({"kv_cache_dtype": "bfloat16"}, {}, {}),
        ({}, {}, {"output_scale": torch.ones(1)}),
    ],
)
def test_unsupported_shapes_fall_back(impl_overrides, meta_overrides, args_kwargs):
    meta = _metadata(decode=False, **meta_overrides)
    q, kv, out = _tensors(meta)
    assert not patch._can_use_paged_cross_attention(
        _impl(**impl_overrides),
        meta,
        q,
        kv,
        out,
        args_kwargs.get("output_scale"),
        None,
    )


def test_decode_only_requires_one_token_per_request():
    meta = _metadata(decode=True, num_actual_tokens=3)
    q, kv, out = _tensors(meta)
    assert not patch._can_use_paged_cross_attention(
        _impl(), meta, q, kv, out, None, None
    )


def test_query_head_size_mismatch_falls_back():
    meta = _metadata(decode=True)
    query, kv_cache, output = _tensors(meta)
    query = torch.zeros_like(query[..., :32])
    output = torch.empty_like(query)
    assert not patch._can_use_paged_cross_attention(
        _impl(), meta, query, kv_cache, output, None, None
    )


def test_non_musa_tensors_fall_back(monkeypatch):
    monkeypatch.setattr(
        patch,
        "_tensor_is_musa",
        lambda tensor: getattr(tensor, "is_musa", False),
    )
    meta = _metadata(decode=True)
    q, kv, out = _tensors(meta)
    assert not patch._can_use_paged_cross_attention(
        _impl(), meta, q, kv, out, None, None
    )


def test_build_q_req_idx_refreshes_when_metadata_changes():
    meta = _metadata(decode=False)
    first = patch._build_q_req_idx(meta, 7, 4, torch.device("cpu"))
    assert first.tolist() == [0, 0, 0, 0, 1, 2, 3]
    meta.query_start_loc = torch.tensor([0, 1, 2, 3, 7], dtype=torch.int32)
    second = patch._build_q_req_idx(meta, 7, 4, torch.device("cpu"))
    assert second.tolist() == [0, 1, 2, 3, 3, 3, 3]


def test_build_q_req_idx_clamps_inconsistent_offsets():
    meta = _metadata(decode=False)
    meta.query_start_loc = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    q_req_idx = patch._build_q_req_idx(meta, 7, 3, torch.device("cpu"))
    assert q_req_idx.tolist() == [0, 1, 2, 2, 2, 2, 2]


def test_wrapper_dispatches_decode_only():
    meta = _metadata(decode=True)
    query, kv_cache, output = _tensors(meta)
    calls = []
    original_calls = []

    def fake_op(**kwargs):
        calls.append(kwargs)
        return kwargs["out"]

    def original(*args):
        original_calls.append(args)
        return output

    wrapped = patch._make_forward(original, fake_op)
    result = wrapped(_impl(), None, query, None, None, kv_cache, meta, output)
    assert result is output
    assert original_calls == []
    assert len(calls) == 1
    assert calls[0]["decode_only"] is True
    assert calls[0]["q_req_idx"] is None
    assert calls[0]["max_seq_len"] == 150
    assert calls[0]["softmax_scale"] == 0.125
    assert calls[0]["out"].shape == (4, 4, 64)


def test_wrapper_dispatches_mixed_batch():
    meta = _metadata(decode=False)
    query, kv_cache, output = _tensors(meta)
    calls = []

    def fake_op(**kwargs):
        calls.append(kwargs)
        return kwargs["out"]

    def original(*args):
        raise AssertionError("original path must not run")

    wrapped = patch._make_forward(original, fake_op)
    wrapped(_impl(), None, query, None, None, kv_cache, meta, output)
    assert calls[0]["decode_only"] is False
    assert calls[0]["q_req_idx"].tolist() == [0, 0, 0, 0, 1, 2, 3]
    assert calls[0]["q"].shape == (7, 4, 64)


def test_wrapper_falls_back_before_execution():
    meta = _metadata(decode=True)
    query, kv_cache, output = _tensors(meta)
    called = []

    def fake_op(**kwargs):
        raise AssertionError("fast path must not run")

    def original(self, layer, q, k, v, cache, metadata, out, *args):
        called.append((q, out))
        return out

    wrapped = patch._make_forward(original, fake_op)
    result = wrapped(
        _impl(attn_type="decoder"),
        None,
        query,
        None,
        None,
        kv_cache,
        meta,
        output,
    )
    assert result is output
    assert len(called) == 1


def test_wrapper_ignores_fast_path_for_extra_arguments():
    meta = _metadata(decode=True)
    query, kv_cache, output = _tensors(meta)
    called = []

    def fake_op(**kwargs):
        raise AssertionError("fast path must not run with extra arguments")

    def original(self, layer, q, k, v, cache, metadata, out, *args, **kwargs):
        called.append((args, kwargs))
        return out

    wrapped = patch._make_forward(original, fake_op)
    result = wrapped(
        _impl(),
        None,
        query,
        None,
        None,
        kv_cache,
        meta,
        output,
        None,
        None,
        "unexpected",
    )
    assert result is output
    assert called == [((None, None, "unexpected"), {})]


def test_wrapper_propagates_fast_path_error_without_retry():
    meta = _metadata(decode=True)
    query, kv_cache, output = _tensors(meta)
    original_called = []

    def failing_op(**kwargs):
        raise RuntimeError("kernel failure")

    def original(*args):
        original_called.append(args)
        return output

    wrapped = patch._make_forward(original, failing_op)
    with pytest.raises(RuntimeError, match="kernel failure"):
        wrapped(_impl(), None, query, None, None, kv_cache, meta, output)
    assert original_called == []


def test_apply_returns_false_without_dispatch_impl(monkeypatch):
    monkeypatch.setattr(patch, "_resolve_paged_cross_attention", lambda: None)
    assert patch.apply_musa_paged_cross_attention_patch() is False


def test_resolve_paged_cross_attention_uses_dispatch(monkeypatch):
    import vllm_fl.dispatch as dispatch

    sentinel = object()
    calls = []

    def resolve(name):
        calls.append(name)
        return sentinel

    monkeypatch.setattr(dispatch, "resolve_op", resolve)
    assert patch._resolve_paged_cross_attention() is sentinel
    assert calls == ["paged_cross_attention"]


def test_resolve_paged_cross_attention_returns_none_on_missing_op(monkeypatch):
    import vllm_fl.dispatch as dispatch

    def missing(name):
        raise LookupError(f"missing {name}")

    monkeypatch.setattr(dispatch, "resolve_op", missing)
    assert patch._resolve_paged_cross_attention() is None
