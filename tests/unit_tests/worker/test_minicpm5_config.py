from types import SimpleNamespace

import pytest
import torch

from vllm_fl.quantization.minicpm5 import supports_minicpm5


def model_config():
    return SimpleNamespace(
        hf_text_config=SimpleNamespace(
            architectures=["LlamaForCausalLM"],
            num_hidden_layers=42,
            hidden_size=2048,
            intermediate_size=6144,
            num_attention_heads=16,
            num_key_value_heads=2,
            head_dim=128,
            vocab_size=130560,
        ),
        dtype=torch.bfloat16,
        quantization=None,
    )


def test_selects_minicpm5_with_renamed_checkpoint():
    config = SimpleNamespace(
        model_config=model_config(),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1
        ),
    )
    assert supports_minicpm5(config)


@pytest.mark.parametrize(
    "model_change,parallel_change",
    [
        ({"num_hidden_layers": 32}, {}),
        ({"num_key_value_heads": 4}, {}),
        ({}, {"tensor_parallel_size": 2}),
        ({}, {"pipeline_parallel_size": 2}),
        ({}, {"decode_context_parallel_size": 2}),
    ],
)
def test_unsupported_config_preserves_the_existing_path(model_change, parallel_change):
    model = model_config()
    vars(model.hf_text_config).update(model_change)
    sizes = {"tensor_parallel_size": 1, "pipeline_parallel_size": 1, **parallel_change}
    config = SimpleNamespace(
        model_config=model, parallel_config=SimpleNamespace(**sizes)
    )
    assert not supports_minicpm5(config)
