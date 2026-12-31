# Copyright (c) 2026 BAAI. All rights reserved.

"""Check the legacy MoE dispatch contract independently of the WNA16 selector."""

import pytest
import torch

from vllm_fl.dispatch import OpManager, SelectionPolicy, policy_context
from vllm_fl.dispatch.backends.reference.reference import ReferenceBackend
from vllm_fl.dispatch.backends.reference.register_ops import register_builtins
from vllm_fl.dispatch.registry import OpRegistry
from vllm_fl.dispatch.types import BackendImplKind, OpImpl

OP = "invoke_fused_moe_triton_kernel"
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _inputs(device, *, down=False, naive=False):
    # Four routes, one nonlocal. The last sorted block is outside the live prefix.
    rows = 4 if down else 2
    return dict(
        A=torch.arange(rows * 6, device=device).reshape(rows, 6).float() - 3,
        B=torch.arange(36, device=device).reshape(2, 3, 6).float() % 11 - 5,
        C=torch.full((2, 2, 6), float("nan"), device=device)[..., ::2],
        A_scale=None,
        B_scale=None,
        topk_weights=torch.tensor([[0.5, 0.25], [0.125, 0.75]], device=device),
        sorted_token_ids=None
        if naive
        else torch.tensor([1, 4, 0, 3, 2, 4, 1, 1], device=device, dtype=torch.int32),
        expert_ids=torch.tensor(
            [1, 0, -1, 1] if naive else [0, 1, -1, 1], device=device, dtype=torch.int32
        ),
        num_tokens_post_padded=torch.tensor(
            [8 if naive else 6], device=device, dtype=torch.int32
        ),
        mul_routed_weight=down,
        top_k=1 if down else 2,
        config={"BLOCK_SIZE_M": 2},
        compute_type=torch.float32,
        use_fp8_w8a8=False,
        use_int8_w8a8=False,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=False,
        B_bias=torch.arange(6, device=device).reshape(2, 3).float(),
    )


def _expected(args, x, weight, routes=(1, 0, -1, 1)):
    output = torch.zeros_like(args["C"])
    for row, expert in enumerate(routes):
        if expert < 0:
            continue
        result = weight[expert] @ x[row // args["top_k"]]
        if args["B_bias"] is not None:
            result += args["B_bias"][expert]
        if args["mul_routed_weight"]:
            result *= args["topk_weights"].flatten()[row]
        output[row // 2, row % 2] = result
    return output


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("down", [False, True])
@pytest.mark.parametrize("naive", [False, True])
def test_projection(device, down, naive):
    args = _inputs(device, down=down, naive=naive)
    if not down:
        args.update(B_bias=None, topk_weights=None)
    expected = _expected(args, args["A"], args["B"])
    assert ReferenceBackend().invoke_fused_moe_triton_kernel(**args) is None
    torch.testing.assert_close(args["C"], expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "mode", ["tensor", "channel", "block", "fp8", "w8a16", "w4a16"]
)
def test_quantized_projection(device, mode):
    args = _inputs(device, down=True)
    x, w = args["A"], args["B"]
    scale = torch.arange(1, 7, device=device).view(2, 3, 1).float() / 8
    if mode == "w4a16":
        codes = (w + 8).to(torch.uint8)
        packed = codes[..., ::2] | (codes[..., 1::2] << 4)
        scale = torch.cat([scale, scale * 2], dim=2)
        args.update(B=packed, B_scale=scale, use_int4_w4a16=True, block_shape=[0, 3])
        w = w * scale.repeat_interleave(3, -1)
    elif mode == "w8a16":
        args.update(B=w.to(torch.int8), B_scale=scale, use_int8_w8a16=True)
        w = w * scale
    else:
        fp8 = mode == "fp8"
        dtype = torch.float8_e4m3fn if fp8 else torch.int8
        args.update(
            A=x.to(dtype), B=w.to(dtype), use_fp8_w8a8=fp8, use_int8_w8a8=not fp8
        )
        x = args["A"].float()
        if mode == "block":
            a = torch.arange(1, 9, device=device).view(4, 2).float() / 4
            b = torch.arange(1, 9, device=device).view(2, 2, 2).float() / 8
            args.update(A_scale=a, B_scale=b, block_shape=[2, 4])
            x = x * a[:, [0, 0, 0, 0, 1, 1]]
            w = w * b[:, [0, 0, 1]][:, :, [0, 0, 0, 0, 1, 1]]
        elif mode == "channel":
            a = torch.arange(1, 5, device=device).view(4, 1).float() / 4
            args.update(A_scale=a, B_scale=scale, per_channel_quant=True)
            x, w = x * a, w * scale
        else:
            args.update(A_scale=x.new_tensor(0.5), B_scale=scale[:, 0, 0])
            x, w = x * 0.5, w * scale[:, :1]
    expected = _expected(args, x, w)
    ReferenceBackend().invoke_fused_moe_triton_kernel(**args)
    torch.testing.assert_close(args["C"], expected)


@pytest.mark.parametrize("device", DEVICES)
def test_dispatch_falls_back_to_reference(device):
    registry = OpRegistry()
    register_builtins(registry)
    manager = OpManager(registry, register_builtins=False)

    def unavailable(*args, **kwargs):
        raise NotImplementedError("unsupported route")

    registry.register_impl(
        OpImpl(OP, "default.flagos", BackendImplKind.DEFAULT, unavailable)
    )
    args = _inputs(device)
    policy = SelectionPolicy.from_dict(
        strict=False, per_op_order={OP: ["flagos", "reference"]}
    )
    with policy_context(policy):
        manager.call(OP, **args)
    assert manager.get_failed_impls(OP)[OP] == {"default.flagos"}
    torch.testing.assert_close(args["C"], _expected(args, args["A"], args["B"]))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP graphs")
def test_graph_replays_changed_routes():
    args = _inputs("cuda", down=True)
    project = ReferenceBackend().invoke_fused_moe_triton_kernel
    project(**args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        project(**args)
    for count, routes in [
        (6, (1, 0, -1, 1)),
        (2, (-1, 1, -1, -1)),
        (0, (-1, -1, -1, -1)),
    ]:
        args["num_tokens_post_padded"].fill_(count)
        if count == 2:
            args["expert_ids"][0] = 1
        args["C"].fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(
            args["C"], _expected(args, args["A"], args["B"], routes)
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_reference_fused_experts(dtype):
    """Run both projections through the plugin's actual CachedOp entry points."""
    from vllm_fl.ops.fused_moe.fused_moe import fused_experts_impl

    ops = ("moe_align_block_size", OP, "silu_and_mul", "moe_sum")
    policy = SelectionPolicy.from_dict(
        strict=True, per_op_order={op: ["reference"] for op in ops}
    )
    opts = dict(device="cuda", dtype=dtype)
    x = torch.arange(64, **opts).view(2, 32) / 64
    w1 = (
        torch.arange(3 * 64 * 32, device="cuda").remainder(5).to(dtype).view(3, 64, 32)
        / 64
    )
    w2 = (
        torch.arange(3 * 32 * 32, device="cuda").remainder(9).to(dtype).view(3, 32, 32)
        / 128
    )
    ids = torch.tensor([[2, 0], [1, 2]], device="cuda", dtype=torch.int32)
    weights = torch.tensor([[0.5, 0.5], [0.25, 0.75]], device="cuda")
    with policy_context(policy):
        actual = fused_experts_impl(x, w1, w2, weights, ids)
    gate, up = (
        torch.einsum("tk,trnk->trn", x.float(), w1[ids].float()).to(dtype).chunk(2, -1)
    )
    hidden = torch.nn.functional.silu(gate) * up
    down = torch.einsum("trk,trnk->trn", hidden.float(), w2[ids].float())
    expected = (down * weights.unsqueeze(-1)).to(dtype).sum(1)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.001)


def test_empty_batch_and_invalid_modes():
    args = _inputs("cpu")
    project = ReferenceBackend().invoke_fused_moe_triton_kernel
    with pytest.raises(ValueError, match="mutually exclusive"):
        project(**{**args, "use_int8_w8a8": True, "use_fp8_w8a8": True})
    with pytest.raises(ValueError, match="B_scale"):
        project(**{**args, "use_int8_w8a16": True})
    with pytest.raises(ValueError, match="per MoE route"):
        project(**{**args, "mul_routed_weight": True, "topk_weights": None})
    args.update(A=args["A"][:0], C=args["C"][:0], expert_ids=args["expert_ids"][:0])
    assert project(**args) is None
