# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU graph-boundary checks and real accelerator capture/replay regression."""

import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def adapter():
    if importlib.util.find_spec("vllm") is not None:
        from vllm_fl.dispatch.backends.flaggems.impl import w8a8_linear as backend
        from vllm_fl.quantization.w8a8 import linear

        yield linear, backend
        return
    # Only external import boundaries are stubbed. The production apply_weights,
    # custom-op schema, fake registration and backend adapter execute unchanged.
    with pytest.MonkeyPatch.context() as patch:
        kernel_module = ModuleType("vllm.model_executor.kernels.linear")

        class Kernel:
            def _get_layer_params(self, layer):
                return layer.weight, layer.weight_scale, None, None, None

        kernel_module.Int8ScaledMMLinearKernel = Kernel
        kernel_module.Int8ScaledMMLinearLayerConfig = object
        utils = ModuleType("vllm.model_executor.layers.quantization.utils")
        utils.replace_parameter = setattr
        dispatch = ModuleType("vllm_fl.dispatch")
        dispatch.CachedOp = lambda name: None
        dispatch.resolve_op = lambda name: None
        fl_utils = ModuleType("vllm_fl.utils")
        fl_utils.is_oot_enabled = lambda: True
        fl_utils.use_flaggems_op = lambda name: True
        for module in (kernel_module, utils, dispatch, fl_utils):
            patch.setitem(sys.modules, module.__name__, module)
        linear = _load("vllm_fl/quantization/w8a8/linear.py", "_w8a8_compile_adapter")
        backend = _load(
            "vllm_fl/dispatch/backends/flaggems/impl/w8a8_linear.py",
            "_w8a8_compile_backend",
        )
    yield linear, backend
    sys.modules.pop("_w8a8_compile_adapter", None)
    sys.modules.pop("_w8a8_compile_backend", None)


def _layer():
    return SimpleNamespace(
        weight=torch.arange(12, dtype=torch.int8).reshape(4, 3),
        weight_scale=torch.tensor([0.1, 0.2, 0.3]),
        input_scale=None,
        input_zero_point=None,
        azp_adj=None,
    )


def _kernel(linear):
    kernel = object.__new__(linear.FLW8A8DynamicLinearKernel)
    kernel.layer_param_names = [
        "weight",
        "weight_scale",
        "input_scale",
        "input_zero_point",
        "azp_adj",
    ]
    return kernel


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_dynamic_fullgraph_preserves_opaque_dispatch(
    adapter, monkeypatch, dtype, with_bias
):
    linear, _ = adapter
    calls = []
    graphs = []
    layer = _layer()
    bias = torch.ones(3, dtype=dtype) if with_bias else None

    def dispatch(x, weight, weight_scale, actual_bias):
        assert not torch.compiler.is_compiling()
        calls.append((x.clone(), weight, weight_scale, actual_bias))
        output = x @ weight.to(x.dtype)
        return output if actual_bias is None else output + actual_bias

    monkeypatch.setattr(linear, "_w8a8_linear", dispatch)
    kernel = _kernel(linear)

    def forward(x):
        return kernel.apply_weights(layer, x, bias)

    def compiler(graph, example_inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(forward, backend=compiler, fullgraph=True, dynamic=True)
    for tokens in (3, 7, 5):
        # A noncontiguous input and leading batch dimension exercise the bridge.
        x = torch.randn(2, 4, tokens, dtype=dtype).transpose(1, 2)
        actual = compiled(x)
        expected = x @ layer.weight.to(dtype)
        if bias is not None:
            expected = expected + bias
        torch.testing.assert_close(actual, expected)
        assert actual.shape == (2, tokens, 3)
        assert actual.dtype == dtype
    assert len(calls) == 3
    assert all(call[0].is_contiguous() for call in calls)
    assert all(
        call[1] is layer.weight and call[2] is layer.weight_scale for call in calls
    )
    assert all(call[3] is bias for call in calls)
    assert graphs
    assert all(
        any(
            node.target == torch.ops.vllm_fl.w8a8_dynamic_per_token_linear.default
            for node in graph.graph.nodes
        )
        for graph in graphs
    )


def test_fake_does_not_resolve_optional_backends(adapter, monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    linear, _ = adapter

    def forbidden(*args):
        raise AssertionError("FakeTensor propagation must not resolve a backend")

    monkeypatch.setattr(linear, "_w8a8_linear", forbidden)
    with FakeTensorMode():
        x = torch.empty(5, 4, dtype=torch.bfloat16)
        weight = torch.empty(4, 3, dtype=torch.int8)
        scale = torch.empty(3)
        output = linear._w8a8_linear_op(x, weight, scale, None)
        assert output.shape == (5, 3)
        assert output.dtype == x.dtype
        assert output.device == x.device
        assert output.stride() == (3, 1)


def test_compiled_invocations_consult_runtime_dispatch(adapter, monkeypatch):
    linear, _ = adapter
    layer = _layer()
    kernel = _kernel(linear)
    compiled = torch.compile(
        lambda x: kernel.apply_weights(layer, x), backend="eager", fullgraph=True
    )
    x = torch.ones(2, 4)
    for offset in (1, 2):
        monkeypatch.setattr(
            linear,
            "_w8a8_linear",
            lambda x, weight, scale, bias, offset=offset: x.new_full(
                (x.shape[0], weight.shape[1]), offset
            ),
        )
        torch.testing.assert_close(compiled(x), torch.full((2, 3), float(offset)))


def test_runtime_failure_is_not_hidden_by_custom_op(adapter, monkeypatch):
    linear, _ = adapter
    calls = []

    def fail(*args):
        calls.append(True)
        raise RuntimeError("kernel launch failed")

    monkeypatch.setattr(linear, "_w8a8_linear", fail)
    layer = _layer()
    kernel = _kernel(linear)
    compiled = torch.compile(
        lambda x: kernel.apply_weights(layer, x), backend="eager", fullgraph=True
    )
    with pytest.raises(RuntimeError, match="kernel launch failed"):
        compiled(torch.ones(2, 4))
    assert calls == [True]


def test_backend_forwards_int8_operands_without_mutation(adapter, monkeypatch):
    linear, backend = adapter
    layer = _layer()
    x = torch.randn(2, 4)
    bias = torch.randn(3)
    quantized = torch.ones(2, 4, dtype=torch.int8)
    scales = torch.ones(2, 1)
    calls = []
    monkeypatch.setattr(
        backend, "_dynamic_per_token_quant_int8", lambda value: (quantized, scales)
    )
    package = ModuleType("flaggems_vllm")

    def scaled_mm(a, b, scale_a, scale_b, *, out_dtype, bias):
        calls.append((a, b, scale_a, scale_b, out_dtype, bias))
        return torch.zeros(2, 3, dtype=out_dtype)

    package.triton_scaled_mm = scaled_mm
    monkeypatch.setitem(sys.modules, "flaggems_vllm", package)
    monkeypatch.setattr(linear, "_w8a8_linear", backend.w8a8_dynamic_per_token_linear)
    originals = [t.clone() for t in (x, layer.weight, layer.weight_scale, bias)]
    output = _kernel(linear).apply_weights(layer, x, bias)
    assert len(calls) == 1
    a, b, scale_a, scale_b, dtype, actual_bias = calls[0]
    assert a is quantized and b is layer.weight
    assert scale_a is scales and scale_b is layer.weight_scale
    assert dtype == x.dtype and actual_bias is bias
    assert output.shape == (2, 3)
    for actual, original in zip((x, layer.weight, layer.weight_scale, bias), originals):
        torch.testing.assert_close(actual, original)
        assert (
            output.untyped_storage().data_ptr() != actual.untyped_storage().data_ptr()
        )


def test_selected_quantizer_is_invoked_once(adapter, monkeypatch):
    _, backend = adapter
    calls = []

    def quantize(x):
        calls.append(x)
        raise RuntimeError("quantizer launch failed")

    def resolve(name):
        assert name == "dynamic_per_token_quant_int8"
        return quantize

    monkeypatch.setattr(backend, "resolve_op", resolve)
    x = torch.ones(2, 4)
    with pytest.raises(RuntimeError, match="quantizer launch failed"):
        backend._dynamic_per_token_quant_int8(x)
    assert len(calls) == 1 and calls[0] is x


def test_empty_tokens_do_not_launch_quantization_or_gemm(adapter, monkeypatch):
    linear, backend = adapter
    package = ModuleType("flaggems_vllm")

    def forbidden(*args, **kwargs):
        raise AssertionError("Empty tokens must not launch a kernel")

    package.triton_scaled_mm = forbidden
    monkeypatch.setitem(sys.modules, "flaggems_vllm", package)
    monkeypatch.setattr(backend, "_dynamic_per_token_quant_int8", forbidden)
    monkeypatch.setattr(linear, "_w8a8_linear", backend.w8a8_dynamic_per_token_linear)
    output = _kernel(linear).apply_weights(_layer(), torch.empty(0, 4))
    assert output.shape == (0, 3)
    assert output.dtype == torch.float32


@pytest.mark.parametrize(
    "available, api, expected",
    [
        (False, None, False),
        (True, None, False),
        (True, 1, False),
        (True, lambda: None, True),
    ],
)
def test_backend_requires_public_int8_api(monkeypatch, available, api, expected):
    logger_module = ModuleType("vllm.logger")
    logger_module.init_logger = logging.getLogger
    monkeypatch.setitem(sys.modules, "vllm.logger", logger_module)
    registration = _load(
        "vllm_fl/dispatch/backends/flaggems/register_ops.py", "_w8a8_registration_test"
    )
    package = ModuleType("flaggems_vllm")
    if api is not None:
        package.triton_scaled_mm = api
    monkeypatch.setitem(sys.modules, "flaggems_vllm", package)
    assert registration._supports_w8a8_linear(lambda: available) is expected
    sys.modules.pop("_w8a8_registration_test", None)


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", [1, 17])
@pytest.mark.parametrize("with_bias", [False, True])
def test_w8a8_accelerator_compile_capture_and_changed_input_replay(
    tokens, with_bias, device
):
    # This test intentionally uses real dispatch and real FlagGems-vLLM kernels.
    from vllm_fl.quantization.w8a8 import linear

    if device.type != "cuda":
        pytest.skip("This regression exercises CUDA-compatible graph APIs")
    x = torch.randn(tokens, 128, device=device, dtype=torch.bfloat16)
    weight = torch.randint(-127, 128, (128, 64), device=device, dtype=torch.int8)
    scale = torch.rand(64, device=device, dtype=torch.float32) * 0.01
    bias = torch.randn(64, device=device, dtype=x.dtype) if with_bias else None
    fn = torch.compile(
        linear._w8a8_linear_op, backend="eager", fullgraph=True, dynamic=True
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn(x, weight, scale, bias)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn(x, weight, scale, bias)
    for _ in range(2):
        x.normal_()
        # Independent FP32 per-token quantization and INT32 accumulation.
        fp32 = x.float().cpu()
        absmax = fp32.abs().amax(dim=1, keepdim=True)
        q = (fp32 * (127.0 / absmax)).round().clamp(-128, 127).to(torch.int32)
        expected = (
            (q @ weight.cpu().to(torch.int32)).float() * (absmax / 127.0) * scale.cpu()
        )
        expected = expected.to(x.dtype)
        if bias is not None:
            expected = expected + bias.cpu()
        expected = expected.to(device)
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected)
