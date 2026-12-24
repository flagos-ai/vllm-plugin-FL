# Copyright (c) 2026 BAAI. All rights reserved.

"""Unit tests for Ascend grouped MoE implementation (enum activation, bias, relu2, input routing weights)."""

import enum
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

MODULE_PATH = (
    Path(__file__).resolve().parents[3]
    / "vllm_fl"
    / "dispatch"
    / "backends"
    / "vendor"
    / "ascend"
    / "impl"
    / "fused_moe.py"
)


class _DummyMoEActivation(enum.Enum):
    SILU = "silu"
    GELU = "gelu"
    RELU2 = "relu2"
    RELU2_NO_MUL = "relu2_no_mul"


def _make_fake_torch_npu():
    mod = types.ModuleType("torch_npu")

    def npu_moe_init_routing_v2(
        x,
        expert_idx,
        *,
        active_num,
        expert_num,
        expert_tokens_num_type,
        expert_tokens_num_flag,
        active_expert_range,
        quant_mode,
    ):
        # Reference count-mode routing for local experts [lo, hi)
        lo, hi = active_expert_range
        M, topk = expert_idx.shape
        flat_e = expert_idx.reshape(-1)
        flat_tok = torch.arange(M).unsqueeze(1).expand(M, topk).reshape(-1)

        routed_rows = []
        counts = []
        row_indices = torch.full((M * topk,), -1, dtype=torch.int32)
        cursor = 0
        for e in range(lo, hi):
            positions = torch.nonzero(flat_e == e, as_tuple=False).reshape(-1)
            counts.append(positions.numel())
            for pos in positions.tolist():
                routed_rows.append(x[flat_tok[pos]])
                row_indices[pos] = cursor
                cursor += 1
        while len(routed_rows) < active_num:
            routed_rows.append(torch.zeros_like(x[0]))
        routed = torch.stack(routed_rows, dim=0)
        expert_tokens = torch.tensor(counts, dtype=torch.int32)
        return routed, row_indices, expert_tokens, None

    def npu_grouped_matmul(
        *,
        x,
        weight,
        split_item,
        group_list_type,
        group_type,
        group_list,
        bias=None,
    ):
        inp = x[0]
        w = weight[0]  # [E, K, N]
        b = bias[0] if bias is not None else None
        out = torch.zeros((inp.size(0), w.size(2)), dtype=inp.dtype)
        offset = 0
        for e, cnt in enumerate(group_list.tolist()):
            if cnt == 0:
                continue
            seg = inp[offset : offset + cnt].float() @ w[e].float()
            if b is not None:
                seg = seg + b[e].float()
            out[offset : offset + cnt] = seg.to(inp.dtype)
            offset += cnt
        return [out]

    def npu_swiglu(x):
        gate, up = x.chunk(2, dim=-1)
        return (F.silu(gate.float()) * up.float()).to(x.dtype)

    def npu_moe_token_unpermute(*, permuted_tokens, sorted_indices, probs):
        if probs is None:
            M = sorted_indices.numel()
            return permuted_tokens[sorted_indices.long()].reshape(M, -1)
        M, topk = probs.shape
        gathered = permuted_tokens[sorted_indices.long()].reshape(M, topk, -1)
        return (gathered.float() * probs.float().unsqueeze(-1)).sum(dim=1).to(
            permuted_tokens.dtype
        )

    mod.npu_moe_init_routing_v2 = npu_moe_init_routing_v2
    mod.npu_grouped_matmul = npu_grouped_matmul
    mod.npu_swiglu = npu_swiglu
    mod.npu_moe_token_unpermute = npu_moe_token_unpermute
    return mod


def _load_ascend_fused_moe():
    fake_npu = _make_fake_torch_npu()
    prev = sys.modules.get("torch_npu")
    sys.modules["torch_npu"] = fake_npu
    try:
        spec = importlib.util.spec_from_file_location("ascend_fused_moe_test", MODULE_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if prev is None:
            sys.modules.pop("torch_npu", None)
        else:
            sys.modules["torch_npu"] = prev


def _ref_moe(x, w1, w2, tw, ti, activation="silu", w1_bias=None, w2_bias=None, on_input=False):
    M, topk = ti.shape
    out = torch.zeros_like(x, dtype=torch.float32)
    for t in range(M):
        for k in range(topk):
            e = ti[t, k].item()
            xt = x[t].float() * (tw[t, k].float() if on_input else 1.0)
            gu = xt @ w1[e].float().T
            if w1_bias is not None:
                gu = gu + w1_bias[e].float()
            if activation == "silu":
                g, u = gu.chunk(2, dim=-1)
                act = F.silu(g) * u
            elif activation == "relu2":
                g, u = gu.chunk(2, dim=-1)
                act = F.relu(g).square() * u
            elif activation == "relu2_no_mul":
                act = F.relu(gu).square()
            else:
                raise ValueError(activation)
            o = act @ w2[e].float().T
            if w2_bias is not None:
                o = o + w2_bias[e].float()
            out[t] += o if on_input else tw[t, k].float() * o
    return out.to(x.dtype)


def test_enum_activation_and_biases():
    mod = _load_ascend_fused_moe()
    torch.manual_seed(0)
    M, K, H, E, topk = 6, 16, 8, 4, 2
    x = torch.randn(M, K, dtype=torch.bfloat16)
    w1 = torch.randn(E, 2 * H, K, dtype=torch.bfloat16) * 0.1
    w2 = torch.randn(E, K, H, dtype=torch.bfloat16) * 0.1
    b1 = torch.randn(E, 2 * H, dtype=torch.bfloat16) * 0.1
    b2 = torch.randn(E, K, dtype=torch.bfloat16) * 0.1
    tw, ti = torch.randn(M, E).softmax(-1).topk(topk, dim=-1)
    tw = tw.to(torch.bfloat16)

    out = mod.fused_experts_impl(
        x, w1, w2, tw, ti, activation=_DummyMoEActivation.SILU, w1_bias=b1, w2_bias=b2
    )
    ref = _ref_moe(x, w1, w2, tw, ti, activation="silu", w1_bias=b1, w2_bias=b2)
    assert torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2)


def test_relu2_and_relu2_no_mul_activations():
    mod = _load_ascend_fused_moe()
    torch.manual_seed(1)
    M, K, H, E, topk = 5, 16, 8, 3, 2
    x = torch.randn(M, K, dtype=torch.float16)
    tw, ti = torch.randn(M, E).softmax(-1).topk(topk, dim=-1)
    tw = tw.to(torch.float16)

    w1_g = torch.randn(E, 2 * H, K, dtype=torch.float16) * 0.1
    w2_g = torch.randn(E, K, H, dtype=torch.float16) * 0.1
    out_g = mod.fused_experts_impl(x, w1_g, w2_g, tw, ti, activation=_DummyMoEActivation.RELU2)
    ref_g = _ref_moe(x, w1_g, w2_g, tw, ti, activation="relu2")
    assert torch.allclose(out_g.float(), ref_g.float(), atol=1e-2, rtol=1e-2)

    w1_ng = torch.randn(E, H, K, dtype=torch.float16) * 0.1
    out_ng = mod.fused_experts_impl(
        x, w1_ng, w2_g, tw, ti, activation=_DummyMoEActivation.RELU2_NO_MUL
    )
    ref_ng = _ref_moe(x, w1_ng, w2_g, tw, ti, activation="relu2_no_mul")
    assert torch.allclose(out_ng.float(), ref_ng.float(), atol=1e-2, rtol=1e-2)


def test_apply_router_weight_on_input_topk1_and_guard():
    mod = _load_ascend_fused_moe()
    torch.manual_seed(2)
    M, K, H, E = 5, 16, 8, 4
    x = torch.randn(M, K, dtype=torch.float16)
    w1 = torch.randn(E, 2 * H, K, dtype=torch.float16) * 0.1
    w2 = torch.randn(E, K, H, dtype=torch.float16) * 0.1
    tw1, ti1 = torch.randn(M, E).softmax(-1).topk(1, dim=-1)
    tw1 = tw1.to(torch.float16)

    out = mod.fused_experts_impl(
        x, w1, w2, tw1, ti1, activation="silu", apply_router_weight_on_input=True
    )
    ref = _ref_moe(x, w1, w2, tw1, ti1, activation="silu", on_input=True)
    assert torch.allclose(out.float(), ref.float(), atol=1e-2, rtol=1e-2)

    tw2, ti2 = torch.randn(M, E).softmax(-1).topk(2, dim=-1)
    with pytest.raises(NotImplementedError, match="top_k == 1"):
        mod.fused_experts_impl(
            x, w1, w2, tw2.to(torch.float16), ti2, apply_router_weight_on_input=True
        )


def test_quantized_weights_still_rejected():
    mod = _load_ascend_fused_moe()
    x = torch.randn(2, 16, dtype=torch.float16)
    w1 = torch.randn(2, 16, 16, dtype=torch.float16)
    w2 = torch.randn(2, 16, 8, dtype=torch.float16)
    tw, ti = torch.randn(2, 2).softmax(-1).topk(1, dim=-1)
    with pytest.raises(NotImplementedError, match="unquantized"):
        mod.fused_experts_impl(x, w1, w2, tw.to(torch.float16), ti, use_fp8_w8a8=True)
