from inspect import unwrap
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig
from vllm.scalar_type import scalar_types

from vllm_fl.quantization.wna16 import awq
from vllm_fl.quantization.wna16.awq import (
    FLAWQInt8Experts,
    FLAWQInt8LinearMethod,
    install_awq_selector,
)


def test_awq_config_accepts_8bit_after_plugin_registration(monkeypatch):
    monkeypatch.setattr(AutoAWQConfig, "TYPE_MAP", {4: scalar_types.uint4})
    monkeypatch.setattr(
        AutoAWQConfig, "get_quant_method", unwrap(AutoAWQConfig.get_quant_method)
    )
    monkeypatch.setattr(
        awq,
        "current_platform",
        SimpleNamespace(is_out_of_tree=lambda: True, vendor_name="hygon"),
    )
    monkeypatch.setattr(awq, "is_oot_enabled", lambda: True)
    install_awq_selector()
    config = AutoAWQConfig(
        weight_bits=8,
        group_size=128,
        zero_point=True,
        lm_head_quantized=False,
        full_config={"version": "gemm"},
    )
    assert config.quant_type == scalar_types.uint8
    assert config.pack_factor == 4


def test_awq_w8a16_linear_layout_round_trip():
    method = object.__new__(FLAWQInt8LinearMethod)
    method.quant_config = type("Config", (), {"group_size": 2})()
    layer = torch.nn.Module()
    layer.qweight = torch.nn.Parameter(
        torch.tensor([[0x0100, 0x0302], [0x0504, 0x0706]], dtype=torch.int32),
        requires_grad=False,
    )
    layer.qzeros = torch.nn.Parameter(
        torch.tensor([[0x0100, 0x0100]], dtype=torch.int32),
        requires_grad=False,
    )
    layer.scales = torch.nn.Parameter(
        torch.ones((1, 8), dtype=torch.float16), requires_grad=False
    )
    output = method.apply(layer, torch.ones((1, 2), dtype=torch.float16))
    expected = torch.tensor([[4, 4, 0, 0, 8, 8, 0, 0]], dtype=torch.float16)
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("local_width", [64, 256])
def test_expert_tp2_loader(rank, local_width):
    hidden = 256
    layer = torch.nn.Module()
    layer.moe_config = SimpleNamespace(tp_size=2, tp_rank=rank)
    config = SimpleNamespace(
        bit8_pack_factor=1, group_size=128, has_zp=True, linear_quant_method="awq"
    )
    method = FLAWQInt8Experts(config, layer.moe_config)
    method.create_weights(
        layer, 2, hidden, local_width, torch.float16, weight_loader=None
    )
    generator = torch.Generator().manual_seed(42)
    local = slice(rank * local_width, (rank + 1) * local_width)
    group_width = min(local_width, config.group_size)
    for projection in ("w1", "w3", "w2"):
        down = projection == "w2"
        inputs, outputs = (
            (2 * local_width, hidden) if down else (hidden, 2 * local_width)
        )
        for field in ("qweight", "qzeros", "scales"):
            rows = inputs if field == "qweight" else inputs // config.group_size
            values = torch.randint(
                256, (rows, outputs), dtype=torch.uint8, generator=generator
            )
            if field == "scales":
                values = values.to(torch.float16)
                packed = values
            else:
                packed = values.view(torch.int32)
            name = ("w2_" if down else "w13_") + field
            param = getattr(layer, name)
            assert param.weight_loader(
                param, packed, name, projection, 1, return_success=True
            )
            if field != "qweight":
                values = values.repeat_interleave(config.group_size, dim=0)
            expected = values[local, :] if down else values[:, local]
            if field != "qweight":
                expected = expected[::group_width]
            if down:
                actual = param[1]
            else:
                offset = local_width if projection == "w3" else 0
                actual = param[1, offset : offset + local_width]
            torch.testing.assert_close(actual, expected.T)


def test_w8_registration_preserves_other_platforms(monkeypatch):
    monkeypatch.setattr(AutoAWQConfig, "TYPE_MAP", {4: scalar_types.uint4})
    monkeypatch.setattr(
        awq, "current_platform", SimpleNamespace(is_out_of_tree=lambda: False)
    )
    install_awq_selector()
    assert 8 not in AutoAWQConfig.TYPE_MAP


@pytest.mark.parametrize("kind", ["skip", "linear", "moe"])
def test_w8_selection_with_disabled_compute(monkeypatch, kind):
    # Keep the loader for output-packed expert bytes even with optimized GEMMs off.
    skipped = object()
    native = {
        "skip": skipped,
        "linear": object.__new__(awq.AutoAWQLinearMethod),
        "moe": object.__new__(awq.MoeWNA16Method),
    }[kind]
    if kind == "moe":
        native.quant_config = SimpleNamespace(
            bit8_pack_factor=1, group_size=128, has_zp=True, linear_quant_method="awq"
        )
    monkeypatch.setattr(AutoAWQConfig, "TYPE_MAP", {4: scalar_types.uint4})
    monkeypatch.setattr(AutoAWQConfig, "get_quant_method", lambda *_: native)
    monkeypatch.setattr(
        awq,
        "current_platform",
        SimpleNamespace(is_out_of_tree=lambda: True, vendor_name="hygon"),
    )
    monkeypatch.setattr(awq, "is_oot_enabled", lambda: True)
    monkeypatch.setattr(awq, "use_flaggems_op", lambda _: False)
    install_awq_selector()
    config = AutoAWQConfig(8, 128, True, False, full_config={"version": "gemm"})
    layer = SimpleNamespace(moe_config=SimpleNamespace(ep_size=1))
    if kind == "skip":
        config.group_size = 32
        assert config.get_quant_method(layer, "skipped") is skipped
    elif kind == "linear":
        with pytest.raises(ValueError, match="requires wna16_linear"):
            config.get_quant_method(layer, "q_proj")
    else:
        assert isinstance(config.get_quant_method(layer, "experts"), FLAWQInt8Experts)
