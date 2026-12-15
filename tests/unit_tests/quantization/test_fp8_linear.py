# Copyright (c) 2026 BAAI. All rights reserved.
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

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.kernels.linear import (
    FP8ScaledMMLinearLayerConfig,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTensorSym,
    kFp8DynamicTokenSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
)
from vllm.platforms import PlatformEnum

from vllm_fl.quantization import fp8 as fl_fp8


def _config(weight_key, act_key):
    return FP8ScaledMMLinearLayerConfig(
        weight_quant_key=weight_key,
        activation_quant_key=act_key,
        weight_shape=(32, 16),
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
    )


@pytest.mark.parametrize(
    ("weight_key", "expected", "message"),
    [
        (kFp8StaticTensorSym, True, None),
        (kFp8StaticChannelSym, False, "per-tensor"),
    ],
)
def test_fp8_linear_requires_per_tensor_weight_scale(weight_key, expected, message):
    supported, reason = fl_fp8.FLFp8DequantBf16LinearKernel.can_implement(
        _config(weight_key, kFp8StaticTensorSym)
    )
    assert supported is expected
    if message is not None:
        assert message in reason


@pytest.mark.parametrize(
    "act_key",
    [kFp8StaticTensorSym, kFp8DynamicTokenSym, kFp8DynamicTensorSym],
)
def test_fp8_linear_accepts_any_activation_scheme(act_key):
    supported, reason = fl_fp8.FLFp8DequantBf16LinearKernel.can_implement(
        _config(kFp8StaticTensorSym, act_key)
    )
    assert supported is True
    assert reason is None


def test_fp8_linear_supported_only_on_thead(monkeypatch):
    monkeypatch.setattr(fl_fp8, "_platform_vendor", lambda: "thead")
    assert fl_fp8.FLFp8DequantBf16LinearKernel.is_supported() == (True, None)
    assert fl_fp8.FLFp8DequantBf16LinearKernel.is_supported(90) == (True, None)

    monkeypatch.setattr(fl_fp8, "_platform_vendor", lambda: "nvidia")
    supported, reason = fl_fp8.FLFp8DequantBf16LinearKernel.is_supported()
    assert supported is False
    assert "T-Head" in reason


def test_fp8_linear_registration_is_idempotent_and_keeps_fallbacks():
    native_kernel = object()
    registry = {PlatformEnum.OOT: [native_kernel]}

    assert fl_fp8.register_fl_fp8_linear_kernel(registry) is True
    assert fl_fp8.register_fl_fp8_linear_kernel(registry) is True
    assert registry[PlatformEnum.OOT] == [
        fl_fp8.FLFp8DequantBf16LinearKernel,
        native_kernel,
    ]


def test_fp8_linear_registration_creates_oot_entry():
    registry = {}
    assert fl_fp8.register_fl_fp8_linear_kernel(registry) is True
    assert registry[PlatformEnum.OOT] == [fl_fp8.FLFp8DequantBf16LinearKernel]


def test_fp8_linear_dequantizes_weight_and_runs_bf16_linear():
    num_out, num_in = 3, 4
    weight_nk = torch.tensor(
        [
            [1.0, -2.0, 0.5, 2.0],
            [0.25, -1.0, 1.5, -0.5],
            [2.0, 0.5, -1.0, 1.0],
        ],
        dtype=torch.bfloat16,
    )
    scale = 0.25
    weight_q = (weight_nk / scale).to(torch.float8_e4m3fn)

    layer = torch.nn.Module()
    # Upstream post-load weight layout is [K, N] (a transposed view of the
    # [N, K] checkpoint tensor).
    layer.register_parameter(
        "weight", torch.nn.Parameter(weight_q.t(), requires_grad=False)
    )
    layer.register_parameter(
        "weight_scale",
        torch.nn.Parameter(torch.tensor([scale], dtype=torch.float32)),
    )
    layer.register_parameter(
        "input_scale",
        torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float32)),
    )

    kernel = object.__new__(fl_fp8.FLFp8DequantBf16LinearKernel)
    kernel.config = _config(kFp8StaticTensorSym, kFp8StaticTensorSym)
    kernel.layer_param_names = [
        "weight",
        "weight_scale",
        "input_scale",
        "input_scale_ub",
    ]
    assert kernel.input_quant_key() is None

    kernel.process_weights_after_loading(layer)

    expected_weight = (weight_q.t().float() * scale).to(torch.bfloat16)
    assert layer.weight.dtype == torch.bfloat16
    assert layer.weight.shape == (num_in, num_out)
    assert torch.equal(layer.weight, expected_weight)
    assert layer.weight_scale.numel() == 1
    assert torch.equal(
        layer.weight_scale.float(), torch.ones_like(layer.weight_scale.float())
    )
    assert getattr(layer, "input_scale", None) is None

    # Second call is a no-op once the weight is already dequantized.
    kernel.process_weights_after_loading(layer)
    assert torch.equal(layer.weight, expected_weight)

    x = torch.tensor(
        [[[1.0, -2.0, 0.5, 0.25], [0.5, 1.0, -1.5, 2.0]]],
        dtype=torch.bfloat16,
    )
    bias = torch.tensor([0.5, -0.25, 0.125], dtype=torch.bfloat16)
    output = kernel.apply_weights(layer, x, bias)
    expected = torch.matmul(x, expected_weight) + bias
    assert output.shape == (1, 2, num_out)
    assert output.dtype == torch.bfloat16
    assert torch.allclose(output, expected)


def test_fp8_linear_apply_scaled_mm_is_not_used():
    kernel = object.__new__(fl_fp8.FLFp8DequantBf16LinearKernel)
    with pytest.raises(NotImplementedError):
        kernel.apply_scaled_mm(
            A=torch.empty(0),
            B=torch.empty(0),
            out_dtype=torch.bfloat16,
            As=torch.empty(0),
            Bs=torch.empty(0),
            bias=None,
            output_shape=[],
        )


def test_static_scaled_fp8_quant_matches_reference_with_padding():
    x = torch.tensor(
        [[1.0, -2.0, 3.0, -4.0], [0.5, 1.5, -2.5, 2.0]], dtype=torch.bfloat16
    )
    scale = torch.tensor([0.5], dtype=torch.float32)
    fp8_min, fp8_max, _ = fl_fp8._fp8_constants()
    expected = (
        (x.float() * scale.reciprocal())
        .clamp(fp8_min, fp8_max)
        .to(torch.float8_e4m3fn)
    )

    result = torch.zeros((4, 4), dtype=torch.float8_e4m3fn)
    fl_fp8._static_scaled_fp8_quant(result, x, scale)
    assert torch.equal(result[:2].float(), expected.float())
    assert torch.equal(result[2:].float(), torch.zeros((2, 4)))

    grouped = torch.zeros((4, 4), dtype=torch.float8_e4m3fn)
    fl_fp8._static_scaled_fp8_quant(grouped, x, scale, group_shape=[-1, -1])
    assert torch.equal(grouped[:2].float(), expected.float())


def test_dynamic_scaled_fp8_quant_matches_reference_with_padding():
    x = torch.tensor(
        [[1.0, -4.0, 2.0, 0.5], [0.25, 0.5, -1.0, 0.75]], dtype=torch.bfloat16
    )
    fp8_min, fp8_max, min_scale = fl_fp8._fp8_constants()
    expected_scale = (x.abs().max().float() / fp8_max).clamp(min=min_scale)
    expected = (
        (x.float() / expected_scale).clamp(fp8_min, fp8_max).to(torch.float8_e4m3fn)
    )

    result = torch.zeros((3, 4), dtype=torch.float8_e4m3fn)
    scale = torch.empty(1, dtype=torch.float32)
    fl_fp8._dynamic_scaled_fp8_quant(result, x, scale)

    assert torch.allclose(scale.reshape(()), expected_scale)
    assert torch.equal(result[:2].float(), expected.float())
    assert torch.equal(result[2:].float(), torch.zeros((1, 4)))


def test_dynamic_per_token_scaled_fp8_quant_matches_reference_with_ub():
    x = torch.tensor(
        [
            [1.0, -2.0, 4.0, -8.0],
            [0.001, -0.001, 0.0005, -0.0005],
        ],
        dtype=torch.bfloat16,
    )
    scale_ub = torch.tensor([0.005], dtype=torch.float32)
    fp8_min, fp8_max, min_scale = fl_fp8._fp8_constants()
    x_max = x.abs().amax(dim=-1, keepdim=True).float().clamp(max=scale_ub)
    expected_scale = (x_max / fp8_max).clamp(min=min_scale)
    expected = (
        (x.float() / expected_scale).clamp(fp8_min, fp8_max).to(torch.float8_e4m3fn)
    )

    result = torch.zeros((4, 4), dtype=torch.float8_e4m3fn)
    scale = torch.zeros((4, 1), dtype=torch.float32)
    fl_fp8._dynamic_per_token_scaled_fp8_quant(result, x, scale, scale_ub)

    assert torch.allclose(scale[:2], expected_scale)
    assert torch.equal(scale[2:], torch.zeros((2, 1)))
    assert torch.equal(result[:2].float(), expected.float())
    assert torch.equal(result[2:].float(), torch.zeros((2, 4)))


def test_install_quant_ops_registers_missing_kernels_once(monkeypatch):
    from vllm_fl.ops import _C_ops_registry

    monkeypatch.setattr(fl_fp8, "_QUANT_OPS_LIB", None)
    monkeypatch.setattr(_C_ops_registry, "register_op_schemas", lambda: None)
    fake_ops = SimpleNamespace(
        static_scaled_fp8_quant=object(),
        dynamic_scaled_fp8_quant=object(),
        dynamic_per_token_scaled_fp8_quant=object(),
    )
    monkeypatch.setattr(fl_fp8, "_quant_ops_namespace", lambda: fake_ops)
    monkeypatch.setattr(fl_fp8, "_has_registered_impl", lambda name: False)
    calls = []

    class _FakeLib:
        def __init__(self, namespace, kind):
            assert namespace == "_C"
            assert kind == "FRAGMENT"

        def impl(self, name, fn, key):
            calls.append((name, fn, key))

    monkeypatch.setattr(fl_fp8.torch.library, "Library", _FakeLib)

    assert fl_fp8.install_thead_fp8_quant_ops() is True
    assert [name for name, _, _ in calls] == list(fl_fp8._FP8_QUANT_OP_NAMES)
    assert all(key == "CompositeImplicitAutograd" for _, _, key in calls)

    calls.clear()
    assert fl_fp8.install_thead_fp8_quant_ops() is False
    assert calls == []


def test_install_quant_ops_keeps_existing_native_kernels(monkeypatch):
    from vllm_fl.ops import _C_ops_registry

    monkeypatch.setattr(fl_fp8, "_QUANT_OPS_LIB", None)
    monkeypatch.setattr(_C_ops_registry, "register_op_schemas", lambda: None)
    fake_ops = SimpleNamespace(
        static_scaled_fp8_quant=object(),
        dynamic_scaled_fp8_quant=object(),
        dynamic_per_token_scaled_fp8_quant=object(),
    )
    monkeypatch.setattr(fl_fp8, "_quant_ops_namespace", lambda: fake_ops)
    monkeypatch.setattr(
        fl_fp8,
        "_has_registered_impl",
        lambda name: name == "static_scaled_fp8_quant",
    )
    calls = []

    class _FakeLib:
        def __init__(self, namespace, kind):
            pass

        def impl(self, name, fn, key):
            calls.append(name)

    monkeypatch.setattr(fl_fp8.torch.library, "Library", _FakeLib)

    assert fl_fp8.install_thead_fp8_quant_ops() is True
    assert calls == [
        "dynamic_scaled_fp8_quant",
        "dynamic_per_token_scaled_fp8_quant",
    ]
