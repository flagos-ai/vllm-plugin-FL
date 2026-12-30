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

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm.model_executor.kernels.linear import (
    Int8ScaledMMLinearLayerConfig,
)
from vllm.platforms import PlatformEnum

from vllm_fl.quantization.w8a8 import linear
from vllm_fl.quantization.w8a8.reference import (
    dynamic_per_token_quant_int8,
    w8a8_linear_reference,
)


@pytest.mark.parametrize(
    (
        "channelwise",
        "static_input",
        "input_symmetric",
        "expected",
        "message",
    ),
    [
        (True, False, True, True, None),
        (False, False, True, False, "per-channel"),
        (True, True, True, False, "dynamic"),
        (True, False, False, False, "symmetric"),
    ],
)
def test_w8a8_linear_accepts_only_canonical_dynamic_token_scheme(
    channelwise,
    static_input,
    input_symmetric,
    expected,
    message,
):
    config = Int8ScaledMMLinearLayerConfig(
        is_channelwise=channelwise,
        is_static_input_scheme=static_input,
        input_symmetric=input_symmetric,
    )
    supported, reason = linear.FLW8A8DynamicLinearKernel.can_implement(config)
    assert supported is expected
    if message is not None:
        assert message in reason


def test_w8a8_linear_registration_is_idempotent():
    registry = {PlatformEnum.OOT: []}

    assert linear.register_fl_w8a8_linear_kernel(registry) is True
    assert linear.register_fl_w8a8_linear_kernel(registry) is True
    assert registry[PlatformEnum.OOT] == [linear.FLW8A8DynamicLinearKernel]


def test_w8a8_linear_registration_keeps_native_fallback():
    native_kernel = object()
    registry = {PlatformEnum.OOT: [native_kernel]}

    assert linear.register_fl_w8a8_linear_kernel(registry) is True
    assert linear.register_fl_w8a8_linear_kernel(registry) is True
    assert registry[PlatformEnum.OOT] == [
        linear.FLW8A8DynamicLinearKernel,
        native_kernel,
    ]


def test_oot_quant_registry_inherits_mxfp8_candidates(monkeypatch):
    from vllm.model_executor.kernels import linear as linear_kernels

    from vllm_fl.quantization import quant_linear
    from vllm_fl.quantization.w8a8 import moe, packed

    candidate = object()
    monkeypatch.setattr(
        quant_linear,
        "_resolve_source_platform",
        lambda: PlatformEnum.CUDA,
    )
    monkeypatch.setitem(
        linear_kernels._POSSIBLE_MXFP8_KERNELS,
        PlatformEnum.CUDA,
        [candidate],
    )
    monkeypatch.delitem(
        linear_kernels._POSSIBLE_MXFP8_KERNELS,
        PlatformEnum.OOT,
        raising=False,
    )
    monkeypatch.setattr(linear, "register_fl_w8a8_linear_kernel", lambda _: True)
    monkeypatch.setattr(moe, "install_fl_w8a8_moe_selector", lambda: None)
    monkeypatch.setattr(packed, "install_packed_w8a8_scheme", lambda: None)

    quant_linear.add_oot_quant_kernel()

    assert linear_kernels._POSSIBLE_MXFP8_KERNELS[PlatformEnum.OOT] == [candidate]


def test_w8a8_linear_uses_common_flaggems_policy(monkeypatch):
    monkeypatch.setattr(linear, "is_oot_enabled", lambda: True)
    monkeypatch.setattr(linear, "_resolve_scaled_mm", lambda: object())
    policy_calls = []

    def allow_flaggems(op_name):
        policy_calls.append(op_name)
        return True

    monkeypatch.setattr(linear, "use_flaggems_op", allow_flaggems)

    supported, reason = linear.FLW8A8DynamicLinearKernel.is_supported()

    assert supported is True
    assert reason is None
    assert policy_calls == [linear.FLAGGEMS_W8A8_LINEAR_OP]


def test_w8a8_linear_policy_disable_falls_back_to_native_candidate(monkeypatch):
    monkeypatch.setattr(linear, "is_oot_enabled", lambda: True)
    monkeypatch.setattr(linear, "use_flaggems_op", lambda op_name: False)

    supported, reason = linear.FLW8A8DynamicLinearKernel.is_supported()

    assert supported is False
    assert "disabled by policy" in reason


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_w8a8_linear_fp8_only_provider_falls_back_to_native_candidate(
    monkeypatch, enabled
):
    monkeypatch.setattr(linear, "is_oot_enabled", lambda: True)
    monkeypatch.setattr(linear, "use_flaggems_op", lambda op_name: True)
    monkeypatch.setenv("VLLM_FL_USE_FLAGGEMS_VLLM", enabled)
    from vllm import platforms

    monkeypatch.setitem(
        vars(platforms), "current_platform", SimpleNamespace(device_type="cpu")
    )

    def fp8_only(*args, **kwargs):
        raise RuntimeError("requires FP8")

    monkeypatch.setattr(linear, "get_flaggems_operator", lambda name: fp8_only)

    supported, reason = linear.FLW8A8DynamicLinearKernel.is_supported()

    assert supported is False
    assert "INT8 scaled-mm provider" in reason


@pytest.mark.parametrize("enabled", [True, False])
def test_w8a8_linear_quantizes_then_calls_flaggems_scaled_mm(monkeypatch, enabled):
    monkeypatch.setenv("VLLM_FL_USE_FLAGGEMS_VLLM", str(int(enabled)))
    calls = []
    x = torch.ones((2, 4), dtype=torch.bfloat16)
    x_q = torch.ones((2, 4), dtype=torch.int8)
    x_scale = torch.full((2, 1), 0.25, dtype=torch.float32)
    weight = torch.ones((4, 3), dtype=torch.int8)
    weight_scale = torch.ones(3, dtype=torch.float32)
    expected = torch.full((2, 3), 2, dtype=torch.bfloat16)

    monkeypatch.setattr(
        linear,
        "_dynamic_per_token_quant_int8",
        lambda value: (x_q, x_scale),
    )
    package = "flaggems_vllm" if enabled else "flag_gems"
    flag_gems = ModuleType(package)

    def fake_scaled_mm(*args, **kwargs):
        calls.append((args, kwargs))
        return expected

    setattr(
        flag_gems,
        "triton_scaled_mm" if package != "flag_gems" else "scaled_mm",
        fake_scaled_mm,
    )
    monkeypatch.setitem(sys.modules, package, flag_gems)

    kernel = object.__new__(linear.FLW8A8DynamicLinearKernel)
    kernel.layer_param_names = [
        "weight",
        "weight_scale",
        "input_scale",
        "input_zero_point",
        "azp_adj",
    ]
    layer = SimpleNamespace(
        weight=weight,
        weight_scale=weight_scale,
        input_scale=None,
        input_zero_point=None,
        azp_adj=None,
    )

    monkeypatch.setattr(linear, "_supports_int8", lambda op, device, dtype: True)
    kernel._scaled_mm = linear._resolve_scaled_mm()
    output = kernel.apply_weights(layer, x)

    assert torch.equal(output, expected)
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[0] is x_q
    assert args[1] is weight
    assert args[2] is x_scale
    assert args[3] is weight_scale
    assert kwargs == {
        "bias": None,
        "out_dtype": torch.bfloat16,
    }


def test_w8a8_linear_weight_layout_and_numerics_match_flaggems_contract(
    monkeypatch,
):
    monkeypatch.setenv("VLLM_FL_USE_FLAGGEMS_VLLM", "0")
    checkpoint_weight = torch.tensor(
        [
            [12, -7, 3, 9],
            [-5, 11, -13, 2],
            [4, 6, -8, 10],
        ],
        dtype=torch.int8,
    )
    checkpoint_scale = torch.tensor(
        [[0.01], [0.025], [0.04]],
        dtype=torch.float32,
    )
    x = torch.tensor(
        [[[1.0, -2.0, 3.0, -4.0], [0.5, 0.25, -0.75, 1.25]]],
        dtype=torch.float32,
    )
    bias = torch.tensor([0.5, -0.25, 0.125], dtype=torch.float32)
    expected = w8a8_linear_reference(
        x,
        checkpoint_weight,
        checkpoint_scale,
        bias,
    )

    layer = torch.nn.Module()
    layer.register_parameter(
        "weight",
        torch.nn.Parameter(checkpoint_weight.clone(), requires_grad=False),
    )
    layer.register_parameter(
        "weight_scale",
        torch.nn.Parameter(checkpoint_scale.clone(), requires_grad=False),
    )
    layer.register_parameter("input_scale", None)
    layer.register_parameter("input_zero_point", None)
    layer.register_parameter("azp_adj", None)

    kernel = object.__new__(linear.FLW8A8DynamicLinearKernel)
    kernel.layer_param_names = [
        "weight",
        "weight_scale",
        "input_scale",
        "input_zero_point",
        "azp_adj",
    ]

    monkeypatch.setattr(
        linear,
        "_dynamic_per_token_quant_int8",
        dynamic_per_token_quant_int8,
    )
    flag_gems = ModuleType("flag_gems")

    def fake_scaled_mm(
        x_q,
        weight,
        x_scale,
        weight_scale,
        *,
        bias,
        out_dtype,
    ):
        assert x_q.shape == (2, 4)
        assert x_scale.shape == (2, 1)
        assert weight.shape == (4, 3)
        assert weight_scale.shape == (3,)
        accumulator = x_q.to(torch.int32) @ weight.to(torch.int32)
        output = accumulator.to(torch.float32) * x_scale * weight_scale.reshape(1, -1)
        if bias is not None:
            output += bias.reshape(1, -1)
        return output.to(out_dtype)

    flag_gems.scaled_mm = fake_scaled_mm
    monkeypatch.setitem(sys.modules, "flag_gems", flag_gems)

    monkeypatch.setattr(linear, "_supports_int8", lambda op, device, dtype: True)
    kernel.process_weights_after_loading(layer)
    assert layer.weight.shape == (4, 3)
    assert layer.weight.stride() == (3, 1)
    assert torch.equal(layer.weight, checkpoint_weight.t().contiguous())
    assert layer.weight_scale.shape == (3,)
    assert layer.weight_scale.dtype == torch.float32
    assert torch.equal(layer.weight_scale, checkpoint_scale.reshape(-1))

    actual = kernel.apply_weights(layer, x, bias)

    assert actual.shape == (1, 2, 3)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_int8_provider_probes_model_dtype_and_scales(monkeypatch, enabled):
    from vllm import platforms

    monkeypatch.setenv("VLLM_FL_USE_FLAGGEMS_VLLM", enabled)
    monkeypatch.setitem(
        vars(platforms), "current_platform", SimpleNamespace(device_type="cpu")
    )
    model = SimpleNamespace(dtype=torch.bfloat16)
    monkeypatch.setattr(
        linear,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(model_config=model),
    )
    calls = []

    def scaled_mm(x, weight, tokens, channels, *, out_dtype, bias):
        calls.append(out_dtype)
        product = x.int() @ weight.int()
        if out_dtype == torch.float16:
            return product.half()
        return (product * tokens * channels).to(out_dtype)

    monkeypatch.setattr(linear, "get_flaggems_operator", lambda name: scaled_mm)
    assert linear._resolve_scaled_mm() is scaled_mm
    assert linear._resolve_scaled_mm() is scaled_mm
    model.dtype = torch.float16
    assert linear._resolve_scaled_mm() is None
    assert calls == [torch.bfloat16, torch.float16]


@pytest.mark.parametrize("broadcast", ["token", "channel"])
def test_int8_provider_rejects_broadcast_of_first_scale(broadcast):
    def scaled_mm(x, weight, tokens, channels, *, out_dtype, bias):
        if broadcast == "token":
            tokens = tokens[:1]
        else:
            channels = channels[:1]
        return ((x.int() @ weight.int()) * tokens * channels).to(out_dtype)

    assert not linear._supports_int8(scaled_mm, torch.device("cpu"), torch.float16)
