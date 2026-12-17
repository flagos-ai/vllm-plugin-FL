# Copyright (c) 2026 BAAI. All rights reserved.
"""Skipped expert routes must not contribute to quantization or reduction."""

import pytest
import torch

from vllm_fl.dispatch import SelectionPolicy, policy_context
from vllm_fl.dispatch.backends.flaggems.impl.fused_moe import (
    _gemm_routes,
    moe_align_block_size_flaggems,
)
from vllm_fl.dispatch.capabilities import get_flaggems_operator
from vllm_fl.ops.fused_moe import fused_moe as moe

MOE_OPS = ("moe_align_block_size", "invoke_fused_moe_triton_kernel", "moe_sum")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP"),
]


@pytest.fixture(autouse=True)
def require_flaggems_moe():
    if any(get_flaggems_operator(op) is None for op in MOE_OPS):
        pytest.skip("requires FlagGems MoE operators")


def test_skipped_block_exceeds_public_capacity():
    ids = torch.tensor([[0, 1, -1]], device="cuda", dtype=torch.int32)
    tokens, experts, padded = moe_align_block_size_flaggems(ids, 16, 2)
    assert tokens.numel() == 33
    assert padded.item() == 32
    for current in (experts, experts.clone(), experts.new_tensor([1, 0, -1])):
        full, blocks, total = _gemm_routes(tokens, current, padded, 3, 16)
        assert total.item() == 48
        assert blocks[:3].tolist() == [*current[:2].tolist(), -1]
        assert full[:48:16].tolist() == [0, 1, 2]


@pytest.mark.parametrize(
    "ep,align", [(True, "flagos"), (False, "flagos"), (True, "reference")]
)
def test_flaggems_skipped_routes_replay(ep, align):
    policy = SelectionPolicy.from_dict(
        strict=True,
        per_op_order={
            op: [align if op == "moe_align_block_size" else "flagos"] for op in MOE_OPS
        },
    )
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.ones((3, 64), **opts)
    eye = torch.eye(64, **opts)
    w1 = torch.cat([eye, eye]).repeat(2, 1, 1)
    w2 = eye.repeat(2, 1, 1)
    weights = torch.tensor([[0.25, 0.75]] * 3, device="cuda")
    ids = torch.tensor([[0, 1]] * 3, device="cuda", dtype=torch.int32)
    mapping = ids.new_tensor([0, 1, -1, -1]) if ep else None
    remote = [2, 3] if ep else [-1, 2]

    def run():
        return moe.fused_experts_impl(
            x,
            w1,
            w2,
            weights,
            ids,
            global_num_experts=4 if ep else 2,
            expert_map=mapping,
        )

    with policy_context(policy):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run()
        for routes in (
            [[0, 1]] * 3,
            [remote] * 3,
            [[0, remote[0]], [remote[1], 1], remote],
            [[1, 0]] * 3,
        ):
            ids.copy_(ids.new_tensor(routes))
            graph.replay()
            local = (ids >= 0) & (ids < 2)
            expected = torch.nn.functional.silu(x).float() * (local * weights).sum(
                1, keepdim=True
            )
            torch.testing.assert_close(out, expected.to(x.dtype), rtol=0.01, atol=0)


def test_dynamic_quantization_and_reduction_across_chunks(monkeypatch):
    # One full chunk followed by a short chunk with only remote routes.
    tokens = 65537
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.ones((tokens, 64), **opts)
    ids = torch.zeros((tokens, 2), device="cuda", dtype=torch.int32)
    ids[:, 1] = 1
    ids[-1, 0] = 1
    eye = torch.eye(64, device="cuda", dtype=torch.int8)
    w1 = torch.cat([eye, eye]).unsqueeze(0)
    w2 = eye.unsqueeze(0)
    scales = []
    empty = torch.empty

    def poison(*args, **kwargs):
        result = empty(*args, **kwargs)
        if result.dtype == torch.bfloat16 and result.shape == (65536 * 2 * 128,):
            result.fill_(float("nan"))
        return result

    def quantize(A, **kwargs):
        scale = A.float().abs().max().clamp_min(1e-10) / 127
        scales.append(scale.item())
        return (A.float() / scale).round().to(torch.int8), scale.reshape(1)

    monkeypatch.setattr(moe, "moe_kernel_quantize_input", quantize)
    monkeypatch.setattr(torch, "empty", poison)
    policy = SelectionPolicy.from_dict(
        strict=True, per_op_order={op: ["flagos"] for op in MOE_OPS}
    )
    with policy_context(policy):
        result = moe.fused_experts_impl(
            x,
            w1,
            w2,
            torch.ones((tokens, 2), device="cuda"),
            ids,
            use_int8_w8a8=True,
            w1_scale=torch.ones(1, device="cuda"),
            w2_scale=torch.ones(1, device="cuda"),
            global_num_experts=2,
            expert_map=ids.new_tensor([0, -1]),
        )
    assert scales[-1] < 1e-10
    torch.testing.assert_close(
        result[:-1], torch.nn.functional.silu(x[:-1]), rtol=0.01, atol=0
    )
    assert result[-1].count_nonzero() == 0
