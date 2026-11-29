# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: ReferenceBackend pure-torch fallbacks.

``vllm_fl/dispatch/backends/reference/reference.py`` (95 missing) holds
the PyTorch reference implementations of the fused MoE ops. Every one of
them is pure tensor math and runs verbatim on CPU with real numeric
assertions against independently computed values.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

ref_mod = pytest.importorskip("vllm_fl.dispatch.backends.reference.reference")

import vllm_fl.dispatch.backends.reference.reference as ref


@pytest.fixture()
def backend():
    return ref.ReferenceBackend()


class TestTopkSoftmaxStage4:
    def test_softmax_topk_math(self, backend):
        gating = torch.tensor([[0.1, 0.7, 0.2], [2.0, 0.5, 0.3]])
        w = torch.zeros(2, 2)
        i = torch.zeros(2, 2, dtype=torch.int32)
        src = torch.zeros(2, 2, dtype=torch.int32)
        backend.topk_softmax(w, i, src, gating, renormalize=False)
        # softmax over dim -1 then top-2
        probs = torch.softmax(gating.float(), dim=-1)
        exp_w, exp_i = torch.topk(probs, 2, dim=-1)
        assert torch.allclose(w, exp_w, atol=1e-6)
        assert torch.equal(i, exp_i)

    def test_renormalize_rescales_weights(self, backend):
        gating = torch.tensor([[0.1, 0.7, 0.2]])
        w = torch.zeros(1, 2)
        i = torch.zeros(1, 2, dtype=torch.int32)
        src = torch.zeros(1, 2, dtype=torch.int32)
        backend.topk_softmax(w, i, src, gating, renormalize=True)
        assert w.sum().item() == pytest.approx(1.0)

    def test_source_rows_kernel_layout(self, backend):
        # upstream layout: k_idx * num_tokens + token_idx
        gating = torch.zeros(3, 4)
        w = torch.zeros(3, 2)
        i = torch.zeros(3, 2, dtype=torch.int32)
        src = torch.zeros(3, 2, dtype=torch.int32)
        backend.topk_softmax(w, i, src, gating)
        # token 0, experts 0/1 -> [0*3+0, 1*3+0]; token 2 -> [2, 5]
        assert src[0].tolist() == [0, 3]
        assert src[2].tolist() == [2, 5]


class TestMoeSumStage4:
    def test_sums_over_expert_dim(self, backend):
        inp = torch.ones(3, 4, 2)
        out = torch.zeros(3, 2)
        backend.moe_sum(inp, out)
        assert torch.equal(out, torch.full((3, 2), 4.0))


class TestBackendContractStage4:
    def test_name_is_reference(self, backend):
        assert backend.name == "reference"

    def test_is_available_with_torch(self, backend):
        assert backend.is_available() is True

    def test_dynamic_quant_returns_pair(self, backend):
        x = torch.tensor([[-1.5, 0.5, 2.5]])
        q, scale = backend.dynamic_per_token_quant_int8(x)
        assert q.shape == x.shape
        assert scale.numel() == 1


class TestSiluAndMulStage4:
    def test_silu_mul_matches_manual(self, backend):
        x = torch.randn(4, 6)
        out = backend.silu_and_mul(None, x)
        gate, up = x[:, :3], x[:, 3:]
        expected = torch.nn.functional.silu(gate) * up
        assert torch.allclose(out, expected, atol=1e-6)


class TestGeluAndMulStage4:
    def test_gelu_mul_matches_manual(self, backend):
        x = torch.randn(4, 6)
        out = backend.gelu_and_mul(None, x)
        gate, up = x[:, :3], x[:, 3:]
        expected = torch.nn.functional.gelu(gate) * up
        assert torch.allclose(out, expected, atol=1e-6)


class TestRmsNormStage4:
    def test_rms_norm_without_residual(self, backend):
        from types import SimpleNamespace as NS

        obj = NS(variance_epsilon=1e-6, weight=torch.randn(8))
        x = torch.randn(3, 8)
        out = backend.rms_norm(obj, x)
        xf = x.float()
        var = xf.square().mean(-1, keepdim=True)
        expected = (xf * torch.rsqrt(var + 1e-6) * obj.weight.float()).to(torch.float32)
        assert torch.allclose(out, expected, atol=1e-5)

    def test_rms_norm_with_residual_accumulates(self, backend):
        from types import SimpleNamespace as NS

        obj = NS(variance_epsilon=1e-6, weight=torch.ones(8))
        x = torch.randn(3, 8)
        res = torch.randn(3, 8)
        out, new_residual = backend.rms_norm(obj, x, residual=res)
        # residual becomes x + residual (float accumulation, back to dtype)
        assert torch.allclose(new_residual, x + res, atol=1e-5)
