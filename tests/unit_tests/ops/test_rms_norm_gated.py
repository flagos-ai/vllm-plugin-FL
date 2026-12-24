# Copyright 2026 FlagOS Contributors

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
@pytest.mark.parametrize(
    "activation,group_size,norm_before_gate,with_gate",
    [
        ("swish", None, True, True),
        ("sigmoid", 32, False, True),
        ("silu", 32, True, False),
    ],
)
def test_compiled_gated_norm_matches_fused(
    activation, group_size, norm_before_gate, with_gate
):
    from vllm.model_executor.layers.fla.ops.layernorm_guard import rmsnorm_fn

    from vllm_fl.ops.rms_norm_gated import rms_norm_gated

    inputs = torch.randn(3, 256, device="cuda", dtype=torch.bfloat16)[:, ::2]
    weight = torch.randn_like(inputs[0])
    bias = torch.randn_like(weight) if with_gate else None
    gate = torch.randn_like(inputs) if with_gate else None
    args = (inputs, weight, bias, gate, 1e-6, group_size, norm_before_gate, activation)
    expected = rmsnorm_fn(*args)
    actual = torch.compile(rms_norm_gated, backend="eager", fullgraph=True)(*args)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_stride=True)
