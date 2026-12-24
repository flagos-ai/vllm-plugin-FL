# Copyright (c) 2026 BAAI. All rights reserved.

"""Real W8A8 launcher capture/replay, separate from CPU mock-heavy unit tests."""

import pytest
import torch

pytestmark = pytest.mark.gpu


@pytest.fixture
def w8a8_dispatch(monkeypatch, device):
    if device.type != "cuda":
        pytest.skip("This regression exercises CUDA-compatible graph APIs")
    from vllm.platforms import current_platform
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    assert current_platform.device_type == "cuda"
    from vllm_fl import dispatch
    from vllm_fl.quantization.w8a8 import linear

    # Explicitly opt this positive test into both real FlagGems providers.
    # Restore policy/manager state so other functional tests keep their defaults.
    monkeypatch.setenv("USE_FLAGGEMS", "1")
    monkeypatch.setenv("VLLM_FL_PREFER", "flagos")
    monkeypatch.setenv(
        "VLLM_FL_FLAGOS_WHITELIST",
        "w8a8_dynamic_per_token_linear,dynamic_per_token_quant_int8",
    )
    monkeypatch.delenv("VLLM_FL_FLAGOS_BLACKLIST", raising=False)
    dispatch.reset_default_manager()
    dispatch.reset_global_policy()
    monkeypatch.setattr(
        linear, "_w8a8_linear", dispatch.CachedOp(linear.FLAGGEMS_W8A8_LINEAR_OP)
    )
    try:
        implementation = dispatch.get_default_manager()._resolve_impl(
            linear.FLAGGEMS_W8A8_LINEAR_OP
        )
        assert implementation.impl_id == "default.flagos"
        yield linear._w8a8_linear_op
    finally:
        dispatch.reset_default_manager()
        dispatch.reset_global_policy()


@pytest.mark.parametrize("tokens", [1, 17])
@pytest.mark.parametrize("with_bias", [False, True])
def test_w8a8_compile_capture_and_changed_input_replay(
    tokens, with_bias, device, w8a8_dispatch
):
    generator = torch.Generator().manual_seed(321 + tokens + int(with_bias))
    row_scale = 2.0 ** (torch.arange(tokens).remainder(3) - 1).float().reshape(-1, 1)

    def next_input():
        # Quarter steps are exactly representable in BF16 and stay away from
        # INT8 rounding ties. The +/-127 anchors make row scales powers of two.
        # This isolates the graph bridge from platform-specific reciprocal
        # rounding, and permits a bitwise independent INT32 reference.
        value = (
            torch.randint(-31, 32, (tokens, 128), generator=generator).float() + 0.25
        )
        value[:, 0] = 127
        value[:, 1] = -127
        return (value * row_scale).to(torch.bfloat16)

    x_cpu = next_input()
    x = x_cpu.to(device)
    weight_cpu = torch.randint(
        -127, 128, (128, 64), generator=generator, dtype=torch.int8
    )
    weight = weight_cpu.to(device)
    scale_cpu = 2.0 ** (-torch.arange(64).remainder(4).float() - 6)
    scale = scale_cpu.to(device)
    bias_cpu = (
        (torch.arange(64).remainder(5).float() / 16).to(x.dtype) if with_bias else None
    )
    bias = bias_cpu.to(device) if with_bias else None
    fn = torch.compile(w8a8_dispatch, backend="eager", fullgraph=True, dynamic=True)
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
        x_cpu = next_input()
        x.copy_(x_cpu)
        # Independent reference: no provider calls or shared quantized buffers.
        fp64 = x_cpu.double()
        absmax = fp64.abs().amax(dim=1, keepdim=True)
        q = (fp64 * 127.0 / absmax).round().clamp(-128, 127).to(torch.int32)
        expected = (
            (q @ weight_cpu.to(torch.int32)).float()
            * (absmax / 127.0).float()
            * scale_cpu
        )
        expected = expected.to(x.dtype)
        if bias_cpu is not None:
            expected = expected + bias_cpu
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
