# SPDX-License-Identifier: Apache-2.0
"""Native projections retain grouping, FP32 scores and changing-input graphs."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="MetaX GPU")


@pytest.mark.parametrize("rows", [8, 24, 48, 980, 4096, 8192])
def test_native_grouped_projection(rows, monkeypatch):
    from vllm_fl.dispatch.backends.flaggems.impl.deepseek_v41_linear import (
        grouped_bf16_linear as fallback,
    )
    from vllm_fl.dispatch.backends.vendor.metax.impl import v41_projections as op
    from vllm_fl.models.deepseek_v41 import metax_tuning

    if torch.cuda.get_device_name().replace(" ", "_") != "MetaX_C550":
        pytest.skip("C550")
    monkeypatch.setattr(metax_tuning, "USE_C550_DP8_1K_TUNING", True)
    inputs = torch.randn((rows, 16384), device="cuda", dtype=torch.bfloat16) * 0.1
    weight = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16) * 0.1
    call = lambda: op.grouped_bf16_linear(inputs, weight, 4)
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    for factor in (0.0, 0.5, -1.0):
        inputs.fill_(factor)
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        expected = fallback(inputs, weight, 4)
        torch.testing.assert_close(output, expected, rtol=0.02, atol=0.015625)


@pytest.mark.parametrize("rows", [8, 48, 980, 4096, 8192])
@pytest.mark.parametrize("channels", [384, 512, 1024])
def test_native_projection_keeps_fp32_output(rows, channels, monkeypatch):
    from vllm_fl.dispatch.backends.vendor.metax.impl import v41_projections as op
    from vllm_fl.models.deepseek_v41 import metax_tuning

    if torch.cuda.get_device_name().replace(" ", "_") != "MetaX_C550":
        pytest.skip("C550")
    monkeypatch.setattr(metax_tuning, "USE_C550_DP8_1K_TUNING", True)
    inputs = torch.randn((rows, 5120), device="cuda", dtype=torch.bfloat16) * 0.2
    weight = torch.randn((channels, 5120), device="cuda", dtype=torch.bfloat16) * 0.2
    unit = torch.ones(1, device="cuda", dtype=torch.float32)
    call = lambda: op.bf16_linear_fp32(inputs, weight, unit)
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    assert output.dtype == torch.float32
    for factor in (0.0, 0.25, -0.5):
        inputs.fill_(factor)
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        independent = inputs[[0, rows - 1]].cpu().float() @ weight.cpu().float().t()
        torch.testing.assert_close(
            output[[0, rows - 1]].cpu(), independent, rtol=1e-4, atol=1e-4
        )
