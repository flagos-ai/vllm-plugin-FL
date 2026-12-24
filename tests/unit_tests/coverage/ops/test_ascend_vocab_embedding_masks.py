# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU numerics for the Ascend vocabulary-parallel embedding masks.

``impl/vocab_parallel_embedding.py`` imports the vLLM embedding stack. The
source is sliced with ``ast`` so the mask arithmetic, the masked forward and
the LM-head bias attribute wiring run against plain CPU tensors and stand-in
base classes.
"""

import ast
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn.parameter import Parameter

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SOURCE = (
    _REPO_ROOT
    / "vllm_fl/dispatch/backends/vendor/ascend/impl/vocab_parallel_embedding.py"
)
_NAMES = {
    "maybe_pad_and_reduce",
    "AscendVocabParallelEmbedding",
    "AscendParallelLMHead",
}


class _QuantizationConfig:
    pass


class _QuantizeMethodBase:
    pass


class _UnquantizedEmbeddingMethod:
    def embedding(self, layer, input_):
        return torch.nn.functional.embedding(input_, layer.weight)


class _VocabParallelEmbedding(nn.Module):
    pass


class _ParallelLMHead(nn.Module):
    pass


def _build_namespace():
    return {
        "torch": torch,
        "nn": nn,
        "Parameter": Parameter,
        "DEFAULT_VOCAB_PADDING_SIZE": 256,
        "QuantizationConfig": _QuantizationConfig,
        "QuantizeMethodBase": _QuantizeMethodBase,
        "UnquantizedEmbeddingMethod": _UnquantizedEmbeddingMethod,
        "VocabParallelEmbedding": _VocabParallelEmbedding,
        "ParallelLMHead": _ParallelLMHead,
        "divide": lambda numerator, denominator: numerator // denominator,
        "get_tp_group": lambda: SimpleNamespace(world_size=1, rank_in_group=0),
        "tensor_model_parallel_all_reduce": lambda value: value,
        "pad_vocab_size": lambda s, p: ((s + p - 1) // p) * p,
        "method_has_implemented_embedding": lambda cls: True,
        "set_weight_attrs": lambda parameter, attrs: None,
    }


def _load():
    tree = ast.parse(_SOURCE.read_text(encoding="utf-8"))
    nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in _NAMES
    ]
    module = ModuleType("_ascend_vocab_embedding_under_test")
    module.__dict__.update(_build_namespace())
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), str(_SOURCE), "exec"),
        module.__dict__,
    )
    return module


_LOADED = False


def _load_under_test():
    """Load the embedding source once, at test time (never at collection)."""
    global _LOADED, ascend_vocab
    if _LOADED:
        return
    ascend_vocab = _load()
    _LOADED = True


@pytest.fixture(autouse=True)
def _under_test():
    _load_under_test()
    yield


def _reference_mask(
    input_ids,
    org_start,
    org_end,
    org_padding,
    added_start,
    added_end,
):
    values = input_ids.tolist()
    masked = []
    invalid = []
    org_span = org_end - org_start
    added_offset = added_start - org_span - org_padding
    for value in values:
        in_org = org_start <= value < org_end
        in_added = added_start <= value < added_end
        if in_org:
            masked.append(value - org_start)
            invalid.append(False)
        elif in_added:
            masked.append(value - added_offset)
            invalid.append(False)
        else:
            masked.append(0)
            invalid.append(True)
    return masked, invalid


def _layer(tp_size=1):
    layer = object.__new__(ascend_vocab.AscendVocabParallelEmbedding)
    layer.tp_size = tp_size
    layer.shard_indices = SimpleNamespace(
        org_vocab_start_index=4,
        org_vocab_end_index=8,
        num_org_vocab_padding=0,
        added_vocab_start_index=8,
        added_vocab_end_index=8,
    )
    return layer


@pytest.mark.parametrize(
    ("added", "padding"),
    [
        ((8, 8), 0),
        ((8, 10), 2),
    ],
)
def test_masked_input_and_mask_match_reference(added, padding):
    layer = _layer()
    layer.shard_indices = SimpleNamespace(
        org_vocab_start_index=4,
        org_vocab_end_index=8,
        num_org_vocab_padding=padding,
        added_vocab_start_index=added[0],
        added_vocab_end_index=added[1],
    )
    input_ids = torch.tensor([0, 3, 4, 5, 7, 8, 9, 10, 99], dtype=torch.long)

    masked, invalid = layer._get_masked_input_and_mask(
        input_ids,
        layer.shard_indices.org_vocab_start_index,
        layer.shard_indices.org_vocab_end_index,
        layer.shard_indices.num_org_vocab_padding,
        layer.shard_indices.added_vocab_start_index,
        layer.shard_indices.added_vocab_end_index,
    )

    expected_masked, expected_invalid = _reference_mask(
        input_ids,
        layer.shard_indices.org_vocab_start_index,
        layer.shard_indices.org_vocab_end_index,
        layer.shard_indices.num_org_vocab_padding,
        layer.shard_indices.added_vocab_start_index,
        layer.shard_indices.added_vocab_end_index,
    )
    assert masked.tolist() == expected_masked
    assert invalid.tolist() == expected_invalid
    assert masked.dtype == input_ids.dtype


def test_masked_input_without_added_vocab_keeps_org_offset():
    layer = _layer()

    masked, invalid = layer._get_masked_input_and_mask(
        torch.tensor([4, 5, 6, 7, 3, 8]),
        *(
            layer.shard_indices.org_vocab_start_index,
            layer.shard_indices.org_vocab_end_index,
            layer.shard_indices.num_org_vocab_padding,
            layer.shard_indices.added_vocab_start_index,
            layer.shard_indices.added_vocab_end_index,
        ),
    )

    assert masked.tolist() == [0, 1, 2, 3, 0, 0]
    assert invalid.tolist() == [False, False, False, False, True, True]


def test_maybe_pad_and_reduce_delegates_to_all_reduce(monkeypatch):
    calls = []

    def all_reduce(value):
        calls.append(value)
        return value + 1

    monkeypatch.setattr(ascend_vocab, "tensor_model_parallel_all_reduce", all_reduce)
    value = torch.zeros(2, 2)

    result = ascend_vocab.maybe_pad_and_reduce(value)

    assert calls == [value]
    torch.testing.assert_close(result, torch.ones(2, 2))


def _embedding_layer(tp_size, weights):
    layer = object.__new__(ascend_vocab.AscendVocabParallelEmbedding)
    layer.tp_size = tp_size
    layer.shard_indices = SimpleNamespace(
        org_vocab_start_index=0,
        org_vocab_end_index=weights.shape[0],
        num_org_vocab_padding=0,
        added_vocab_start_index=weights.shape[0],
        added_vocab_end_index=weights.shape[0],
    )
    layer.quant_method = _UnquantizedEmbeddingMethod()
    layer.weight = weights
    return layer


def test_forward_origin_masks_and_reduces_when_sharded(monkeypatch):
    weights = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    layer = _embedding_layer(tp_size=2, weights=weights)
    reduced = []

    def reduce(value):
        reduced.append(value.clone())
        return value

    monkeypatch.setattr(ascend_vocab, "maybe_pad_and_reduce", reduce)
    input_ids = torch.tensor([0, 1, 2, 9])

    output = layer._forward_origin(input_ids)

    # Out-of-shard rows are embedded as index zero and then masked to zero.
    torch.testing.assert_close(
        reduced[0],
        torch.tensor([[1.0, 1.0], [2.0, 2.0], [0.0, 0.0], [0.0, 0.0]]),
    )
    torch.testing.assert_close(output, reduced[0])


def test_forward_origin_skips_collectives_when_unsharded(monkeypatch):
    weights = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    layer = _embedding_layer(tp_size=1, weights=weights)
    monkeypatch.setattr(
        ascend_vocab,
        "maybe_pad_and_reduce",
        lambda value: pytest.fail("unsharded forward must not reduce"),
    )
    input_ids = torch.tensor([0, 2])

    output = layer._forward_origin(input_ids)

    torch.testing.assert_close(output, weights[input_ids])


def test_forward_dispatches_on_configured_embed_type(monkeypatch):
    layer = _layer()
    calls = []
    monkeypatch.setattr(
        ascend_vocab.AscendVocabParallelEmbedding,
        "_forward_embed_tp",
        lambda self, value: calls.append(("tp", value)) or "tp-result",
    )
    monkeypatch.setattr(
        ascend_vocab.AscendVocabParallelEmbedding,
        "_forward_origin",
        lambda self, value: calls.append(("origin", value)) or "origin-result",
    )

    layer.forward_type = "embed_tp"
    assert layer.forward("input") == "tp-result"
    layer.forward_type = None
    assert layer.forward("input") == "origin-result"
    assert calls == [("tp", "input"), ("origin", "input")]


def _lazy_init(self, *args, **kwargs):
    nn.Module.__init__(self)
    self.num_embeddings_per_partition = 4
    self.weight_loader = "loader"


def test_lm_head_bias_registers_output_dim_and_loader(monkeypatch):
    monkeypatch.setattr(
        ascend_vocab.AscendVocabParallelEmbedding,
        "__init__",
        _lazy_init,
    )
    recorded = []
    monkeypatch.setattr(
        ascend_vocab,
        "set_weight_attrs",
        lambda parameter, attrs: recorded.append((parameter, dict(attrs))),
    )

    head = ascend_vocab.AscendParallelLMHead(
        8, 4, bias=True, params_dtype=torch.float16
    )

    assert head.bias.shape == (4,)
    assert head.bias.dtype == torch.float16
    assert recorded[0][1] == {"output_dim": 0, "weight_loader": "loader"}


def test_lm_head_without_bias_registers_none(monkeypatch):
    monkeypatch.setattr(
        ascend_vocab.AscendVocabParallelEmbedding,
        "__init__",
        _lazy_init,
    )
    monkeypatch.setattr(
        ascend_vocab,
        "set_weight_attrs",
        lambda parameter, attrs: pytest.fail("no bias means no weight attrs"),
    )

    head = ascend_vocab.AscendParallelLMHead(
        8, 4, bias=False, params_dtype=torch.float16
    )

    assert head.bias is None
    assert head.quant_config is None
