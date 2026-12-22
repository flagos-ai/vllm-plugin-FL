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

"""Routing tests for the OOT VocabParallelEmbedding dispatch op."""

from __future__ import annotations

import importlib
import types

import pytest
import torch

from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

from vllm_fl.dispatch.backends.flaggems.flaggems import FlagGemsBackend
from vllm_fl.dispatch.backends.reference.reference import ReferenceBackend
from vllm_fl.ops import embedding as embedding_ops
from vllm_fl.ops.embedding import VocabParallelEmbeddingFL


class QuantizedEmbeddingMethod:
    pass


def _make_layer(tp_size=1, quant_method=None):
    layer = object.__new__(VocabParallelEmbeddingFL)
    layer.tp_size = tp_size
    layer.quant_method = quant_method or UnquantizedEmbeddingMethod()
    layer.weight = torch.randn(16, 8)
    return layer


def test_vocab_parallel_embedding_routes_through_unified_dispatch(monkeypatch):
    monkeypatch.setattr(embedding_ops.current_platform, "device_type", "musa")
    layer = _make_layer()
    indices = torch.tensor([0, 3, 7], dtype=torch.int64)
    sentinel = torch.empty(3, 8)
    calls = []

    def _fake_embedding(obj, input_):
        calls.append((obj, input_))
        return sentinel

    monkeypatch.setattr(embedding_ops, "_embedding", _fake_embedding)

    result = layer.forward(indices)

    assert result is sentinel
    assert calls == [(layer, indices)]
    assert indices.dtype == torch.int64


def test_vocab_parallel_embedding_keeps_upstream_path_for_tp_and_quantized(
    monkeypatch,
):
    sentinel = object()
    calls = []

    def _fake_super(self, input_):
        calls.append((self, input_))
        return sentinel

    monkeypatch.setattr(
        "vllm.model_executor.layers.vocab_parallel_embedding.VocabParallelEmbedding.forward",
        _fake_super,
    )

    indices = torch.tensor([0, 1], dtype=torch.int32)
    tp_layer = _make_layer(tp_size=2)
    quant_layer = _make_layer(quant_method=QuantizedEmbeddingMethod())
    float_layer = _make_layer()
    large_layer = _make_layer()
    large_layer.weight = types.SimpleNamespace(numel=lambda: 2**31)
    non_musa_layer = _make_layer()
    int32_layer = _make_layer()

    assert tp_layer.forward(indices) is sentinel
    assert quant_layer.forward(indices) is sentinel
    assert float_layer.forward(indices.float()) is sentinel
    assert large_layer.forward(indices) is sentinel
    assert int32_layer.forward(indices) is sentinel

    monkeypatch.setattr(embedding_ops.current_platform, "device_type", "cuda")
    assert non_musa_layer.forward(indices) is sentinel
    assert len(calls) == 6


def test_flaggems_embedding_passes_int32_indices(monkeypatch):
    flaggems_embedding = importlib.import_module("flag_gems.ops.embedding")
    obj = types.SimpleNamespace(weight=torch.randn(16, 8))
    indices = torch.tensor([1, 4], dtype=torch.int32)
    sentinel = torch.empty(2, 8)
    calls = []

    def _fake_gems(weight, idx):
        calls.append((weight, idx))
        return sentinel

    monkeypatch.setattr(flaggems_embedding, "embedding", _fake_gems)

    result = FlagGemsBackend().embedding(obj, indices)

    assert result is sentinel
    assert calls == [(obj.weight, indices)]
    assert indices.dtype == torch.int32


def test_reference_embedding_matches_torch():
    obj = types.SimpleNamespace(weight=torch.randn(16, 8))
    indices = torch.tensor([0, 2, 5], dtype=torch.int32)
    expected = obj.weight.index_select(0, indices.long())

    result = ReferenceBackend().embedding(obj, indices)

    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_vocab_parallel_embedding_real_dispatch_reaches_flaggems(monkeypatch):
    pytest.importorskip("flag_gems")
    pytest.importorskip("flaggems_vllm")
    from vllm_fl.dispatch import get_default_manager, reset_default_manager
    from vllm_fl.dispatch.backends.flaggems import register_ops

    gems_embedding = importlib.import_module("flag_gems.ops.embedding")

    monkeypatch.setattr(embedding_ops.current_platform, "device_type", "musa")
    monkeypatch.setattr(
        register_ops,
        "use_flaggems_op",
        lambda op_name: op_name == "embedding",
    )
    reset_default_manager()
    try:
        manager = get_default_manager()
        manager.ensure_initialized()
        layer = _make_layer()
        indices = torch.tensor([0, 3, 7], dtype=torch.int64)
        sentinel = torch.empty(3, 8)
        calls = []

        def _fake_gems(weight, idx):
            calls.append((weight, idx))
            return sentinel

        monkeypatch.setattr(gems_embedding, "embedding", _fake_gems)

        result = layer.forward(indices)

        assert result is sentinel
        assert calls == [(layer.weight, indices)]
        assert manager.resolve("embedding") is not None
    finally:
        reset_default_manager()


def test_embedding_flaggems_uses_custom_op_boundary_while_compiling(monkeypatch):
    from vllm_fl.dispatch.backends.flaggems.impl import (
        embedding as embedding_impl,
        musa_ops,
    )

    weight = types.SimpleNamespace(device=types.SimpleNamespace(type="musa"))
    obj = types.SimpleNamespace(weight=weight)
    indices = torch.tensor([1, 4], dtype=torch.int32)
    sentinel = torch.empty(2, 8)
    calls = []

    monkeypatch.setattr(embedding_impl.current_platform, "device_type", "musa")
    monkeypatch.setattr(
        musa_ops,
        "embedding",
        lambda w, idx: calls.append(("custom", w, idx)) or sentinel,
    )
    monkeypatch.setattr(
        embedding_impl.torch.compiler,
        "is_compiling",
        lambda: True,
    )

    with torch.no_grad():
        result = embedding_impl.embedding_flaggems(obj, indices)

    assert result is sentinel
    assert calls == [("custom", weight, indices)]


def test_embedding_flaggems_eager_calls_flag_gems(monkeypatch):
    from vllm_fl.dispatch.backends.flaggems.impl import embedding as embedding_impl

    gems_embedding = importlib.import_module("flag_gems.ops.embedding")

    weight = types.SimpleNamespace(device=types.SimpleNamespace(type="musa"))
    obj = types.SimpleNamespace(weight=weight)
    indices = torch.tensor([1, 4], dtype=torch.int32)
    sentinel = torch.empty(2, 8)
    calls = []

    monkeypatch.setattr(embedding_impl.current_platform, "device_type", "musa")
    monkeypatch.setattr(
        embedding_impl.torch.compiler,
        "is_compiling",
        lambda: False,
    )
    monkeypatch.setattr(
        gems_embedding,
        "embedding",
        lambda w, idx: calls.append((w, idx)) or sentinel,
    )

    result = embedding_impl.embedding_flaggems(obj, indices)

    assert result is sentinel
    assert calls == [(weight, indices)]
