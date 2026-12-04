# SPDX-License-Identifier: Apache-2.0
"""Check wo_a after the quantizer has installed its final weight layout."""

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("layout", ["packed", "int8", "fp8_per_tensor"])
def test_wo_a_keeps_quantized_linear(monkeypatch, layout):
    from vllm_fl.models.deepseek_v4 import ColumnParallelLinear, WOAColumnParallelLinear
    from vllm_fl.ops.deepseek_v4_attention import (
        DeepseekV4MultiHeadLatentAttentionFLWrapper,
    )

    def load(layer):
        if layout == "packed":
            layer.weight_packed = torch.empty((4, 1), dtype=torch.int32)
        else:
            dtype = torch.int8 if layout == "int8" else torch.float8_e4m3fn
            layer.weight = torch.empty((4, 4), dtype=dtype)
        layer.weight_scale = torch.ones(1)

    def init(layer, **kwargs):
        torch.nn.Module.__init__(layer)
        layer.quant_method = SimpleNamespace(process_weights_after_loading=load)

    monkeypatch.setattr(ColumnParallelLinear, "__init__", init)
    layer = WOAColumnParallelLinear(4, 4)
    layer.is_bmm = True
    layer.bmm_batch_size = 2
    layer.quant_method.process_weights_after_loading(layer)
    if layout == "packed":
        assert not hasattr(layer, "weight")
    else:
        assert layer.weight.shape == (4, 4)

    def attention(hidden, positions, out, name):
        out.fill_(float("nan"))
        out[:, :2] = hidden.reshape(-1, 2, 4)

    monkeypatch.setattr(
        torch.ops.vllm, "deepseek_v4_attention_fl", attention, raising=False
    )
    # Each group must select its own output columns after inverse RoPE.
    layer.forward = lambda x: x
    wrapper = SimpleNamespace(
        wo_a=layer,
        wo_b=torch.nn.Identity(),
        n_local_groups=2,
        n_local_heads=2,
        padded_heads=16,
        head_dim=4,
        nope_head_dim=2,
        rope_head_dim=2,
        o_lora_rank=2,
        layer_name="test",
        rotary_emb=SimpleNamespace(cos_sin_cache=torch.tensor([[0.0, 1.0]])),
    )
    out = DeepseekV4MultiHeadLatentAttentionFLWrapper.forward(
        wrapper, torch.tensor([0]), torch.arange(8, dtype=torch.float32).view(1, 8)
    )
    torch.testing.assert_close(out, torch.tensor([[0.0, 1.0, 7.0, -6.0]]))
