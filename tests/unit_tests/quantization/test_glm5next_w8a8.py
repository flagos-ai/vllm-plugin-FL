# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Keep GLM5Next's INT8 scales on the native packed parameter loading path."""

from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def engine_config():
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    weight = dict(type="int", num_bits=8, strategy="channel", symmetric=True)
    activation = dict(
        type="int", num_bits=8, strategy="token", symmetric=True, dynamic=True
    )
    quant = CompressedTensorsConfig.from_config(
        {
            "quant_method": "compressed-tensors",
            "format": "int-quantized",
            "config_groups": {
                "g": {
                    "targets": ["Linear"],
                    "weights": weight,
                    "input_activations": activation,
                }
            },
        }
    )
    quant.target_scheme_map["RoutedExperts"] = quant.target_scheme_map["Linear"]
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="glm5_next")),
        load_config=SimpleNamespace(load_format="dummy"),
        quant_config=quant,
    )


def test_mla_int8_scale_routing(monkeypatch, engine_config):
    from vllm.models.glm5next.common import model, mtp

    from vllm_fl.models.glm5next import install_glm5next_w8a8

    cfg = engine_config
    # Undo the model-local installation after this test.
    monkeypatch.setattr(
        model.Glm5NextMLAAttention, "__init__", model.Glm5NextMLAAttention.__init__
    )
    for module in (model, mtp):
        monkeypatch.setattr(
            module, "_try_load_fp8_attn_proj", module._try_load_fp8_attn_proj
        )
    original_init = model.Glm5NextMLAAttention.__init__
    with monkeypatch.context() as mismatch:
        mismatch.setattr(mtp, "_try_load_fp8_attn_proj", lambda *args: None)
        with pytest.raises(RuntimeError, match="loaders differ"):
            install_glm5next_w8a8(cfg)
        assert model.Glm5NextMLAAttention.__init__ is original_init
    with monkeypatch.context() as fault:
        from vllm_fl.models import glm5next

        original_loader = model._try_load_fp8_attn_proj

        def fail_draft(owner, name, value):
            if owner is mtp and value is not original_loader:
                raise RuntimeError("injected draft installation failure")
            setattr(owner, name, value)

        fault.setattr(glm5next, "setattr", fail_draft, raising=False)
        with pytest.raises(RuntimeError, match="injected draft"):
            install_glm5next_w8a8(cfg)
        assert (
            model._try_load_fp8_attn_proj
            is mtp._try_load_fp8_attn_proj
            is original_loader
        )
        assert model.Glm5NextMLAAttention.__init__ is original_init
    install_glm5next_w8a8(cfg)
    installed = model._try_load_fp8_attn_proj
    install_glm5next_w8a8(cfg)
    assert model._try_load_fp8_attn_proj is mtp._try_load_fp8_attn_proj is installed

    prefix = "model.layers.45.mtp_block.self_attn."
    for source, dest in (
        ("q_a_proj", "fused_qkv_a_proj"),
        ("kv_a_proj_with_mqa", "fused_qkv_a_proj"),
        ("q_b_proj", "q_b_proj"),
        ("o_proj", "o_proj"),
    ):
        scale = torch.ones(8, 1)
        params = {
            prefix + dest + ".weight": torch.empty(8, 32, dtype=torch.int8),
            prefix + dest + ".weight_scale": scale,
        }
        pending = {}
        assert not installed(
            prefix + source + ".weight_scale", scale, pending, params, set(), 0
        )
        assert not pending
        # A BF16 projection receiving an FP8 checkpoint still buffers its scale.
        del params[prefix + dest + ".weight_scale"]
        params[prefix + dest + ".weight"] = torch.empty(8, 32, dtype=torch.bfloat16)
        assert installed(
            prefix + source + ".weight_scale_inv", scale, pending, params, set(), 0
        )
        assert pending


def test_draft_fused_exclusions_remain_local(monkeypatch, engine_config):
    from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
        should_ignore_layer,
    )
    from vllm.models.glm5next.common import model, mtp

    from vllm_fl.models.glm5next import install_glm5next_w8a8

    quant = engine_config.quant_config
    prefix = "model.layers.45.self_attn"
    original_rule = "model.language_model.layers.45.self_attn.q_a_proj"
    quant.ignore = [original_rule]
    observed = []

    def init(self, vllm_config, quant_config=None, prefix=""):
        observed.append(quant_config)

    monkeypatch.setattr(model.Glm5NextMLAAttention, "__init__", init)
    for module in (model, mtp):
        monkeypatch.setattr(
            module, "_try_load_fp8_attn_proj", module._try_load_fp8_attn_proj
        )
    install_glm5next_w8a8(engine_config)
    model.Glm5NextMLAAttention.__init__(object(), engine_config, None, prefix)
    draft = observed[0]
    assert quant.ignore == [original_rule]
    assert "fused_qkv_a_proj" not in quant.packed_modules_mapping
    assert draft.ignore == [f"{prefix}.q_a_proj"]
    with pytest.raises(ValueError, match="different quantization schemes"):
        should_ignore_layer(
            f"{prefix}.fused_qkv_a_proj", draft.ignore, draft.packed_modules_mapping
        )


def test_fused_projection_requires_each_scale_before_repack():
    from vllm_fl.models.glm5next import _require_projection_weights

    def load(param, tensor, shard):
        param[shard].copy_(tensor)

    calls = []
    linear = SimpleNamespace(
        prefix="layer.self_attn.fused_qkv_a_proj",
        weight=torch.empty(2, 4, dtype=torch.int8),
        weight_scale=torch.empty(2, 1),
        quant_method=SimpleNamespace(process_weights_after_loading=calls.append),
    )
    linear.weight.weight_loader = linear.weight_scale.weight_loader = load
    _require_projection_weights(linear, (0, 1))
    for shard in (0, 1):
        linear.weight.weight_loader(
            linear.weight, torch.ones(4, dtype=torch.int8), shard
        )
    linear.weight_scale.weight_loader(linear.weight_scale, torch.ones(1), 0)
    with pytest.raises(ValueError, match="weight_scale.*1"):
        linear.quant_method.process_weights_after_loading(linear)
    with pytest.raises(ValueError, match="floating-point scale"):
        linear.weight_scale.weight_loader(
            linear.weight_scale, torch.ones(1, dtype=torch.int8), 1
        )
    assert not calls
    linear.weight_scale.weight_loader(linear.weight_scale, torch.ones(1), 1)
    linear.quant_method.process_weights_after_loading(linear)
    assert calls == [linear]
