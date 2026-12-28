# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the Ascend Qwen4 config, layout and single-request contract."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import Qwen4ExpConfig

from vllm_fl.configs.qwen4_moe import Qwen4MoeConfig
from vllm_fl.models.qwen4_moe import (
    Qwen4MoeForConditionalGeneration,
    _Experts,
    _validate_recipe,
)


def test_config_does_not_mutate_qwen4_exp():
    raw = {
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "num_experts": 256,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "mrope_section": [11, 11, 10],
                "mrope_interleaved": True,
            },
        },
        "vision_config": {"model_type": "qwen4_moe_vision"},
        "quantization_config": {"quant_method": "compressed-tensors"},
    }
    cfg = Qwen4MoeConfig.from_dict(raw)
    assert "mrope_section" not in cfg.text_config.rope_parameters
    assert "mrope_section" in raw["text_config"]["rope_parameters"]
    assert cfg.text_config.num_experts == 256
    assert cfg.text_config.model_type == "qwen4_exp_text"
    assert cfg.vision_config.model_type == "qwen4_exp_vision"
    assert cfg.quantization_config == raw["quantization_config"]
    assert Qwen4ExpConfig.model_type == "qwen4_exp"
    assert raw["text_config"]["model_type"] == "qwen4_moe_text"


def _empty_model():
    model = Qwen4MoeForConditionalGeneration.__new__(Qwen4MoeForConditionalGeneration)
    nn.Module.__init__(model)
    model.model = nn.Module()
    return model


def test_expert_weight_and_scale_layout():
    model = _empty_model()
    cfg = SimpleNamespace(num_experts=2, hidden_size=8, moe_intermediate_size=4)
    model.model.mlp = nn.Module()
    experts = model.model.mlp.experts = _Experts(cfg, "cpu")
    weights = []
    for i in range(2):
        for j, proj in enumerate(("gate_proj", "up_proj", "down_proj")):
            key = f"model.language_model.mlp.experts.{i}.{proj}.weight"
            shape = (8, 4) if j == 2 else (4, 8)
            weights.append((key, torch.full(shape, 10 * i + j, dtype=torch.int8)))
            weights.append(
                (key + "_scale", torch.full((shape[0], 1), 10 * i + j + 0.5))
            )
    model.load_weights(reversed(weights))
    assert (experts.w13[1, :4] == 10).all()
    assert (experts.w13[1, 4:] == 11).all()
    assert (experts.w13_scale[0, 4:] == 1.5).all()
    assert (experts.w2_scale[1] == 12.5).all()
    with pytest.raises(ValueError, match="expert weights"):
        model.load_weights(weights[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        model.load_weights(weights + weights[:1])


def test_ple_out_of_order_and_incomplete_shards():
    model = _empty_model()
    model.model.ngram_embedding = nn.Embedding(6, 2, device="meta")
    shards = [
        (
            f"model.language_model.ngram_embedding.shard_{i}.weight",
            torch.full((2, 2), i, dtype=torch.bfloat16),
        )
        for i in (2, 0, 1)
    ]
    with pytest.raises(ValueError, match="Incomplete"):
        model.load_weights(shards[:2])
    model.load_weights(shards)
    emb = model.model.ngram_embedding.weight
    assert emb.device.type == "cpu"
    assert emb[:, 0].tolist() == [0, 0, 1, 1, 2, 2]


def test_single_sequence_cache():
    model = _empty_model()
    seen = []

    def decode(input_ids, past_key_values, use_cache):
        seen.append(past_key_values)
        return SimpleNamespace(last_hidden_state=input_ids, past_key_values=len(seen))

    model.model.forward = decode
    model(torch.tensor([4, 5]), torch.tensor([0, 1]))
    model(torch.tensor([6]), torch.tensor([2]))
    model(torch.tensor([7]), torch.tensor([0]))
    assert seen == [None, 1, None]
    with pytest.raises(ValueError, match="position"):
        model(torch.tensor([8]), torch.tensor([3]))


def test_recipe_rejects_weight_only_or_static_quantization():
    group = {
        "weights": dict(
            num_bits=8, type="int", strategy="channel", symmetric=True, dynamic=False
        )
    }
    quant = {"format": "int-quantized", "config_groups": {"w8a8": group}}
    with pytest.raises(ValueError, match="dynamic"):
        _validate_recipe(quant)
    group["input_activations"] = dict(
        num_bits=8, type="int", strategy="token", symmetric=True, dynamic=True
    )
    _validate_recipe(quant)
    group["input_activations"].update(strategy="tensor", dynamic=False)
    with pytest.raises(ValueError, match="dynamic"):
        _validate_recipe(quant)
