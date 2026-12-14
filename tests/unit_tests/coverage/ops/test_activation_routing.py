# Copyright (c) 2026 BAAI. All rights reserved.
"""MoE activation routing, dispatch ops and w8a8 packing helpers on CPU.

Every case drives the real production function with CPU tensors; the
dispatch boundary (CachedOp) is replaced with numeric oracles and the
fallback delegation is recorded through the upstream symbol.
"""

import pytest
import torch

pytest.importorskip("vllm", reason="requires real vllm")

from vllm.model_executor.layers.fused_moe.activation import (  # noqa: E402
    ApplyMoEActivationConfig,
    MoEActivation,
)

import vllm_fl.ops.fused_moe.activation as act_mod  # noqa: E402
from vllm_fl.dispatch import CachedOp  # noqa: E402


def _oracle_silu_and_mul(x):
    d = x.shape[-1] // 2
    return torch.nn.functional.silu(x[..., :d]) * x[..., d:]


def _oracle_gelu_and_mul(x):
    d = x.shape[-1] // 2
    return torch.nn.functional.gelu(x[..., :d]) * x[..., d:]


@pytest.fixture
def oracle_ops(monkeypatch):
    """Replace the CachedOp boundary with plain numeric oracles."""
    installed = {}

    def fake_call(self, *args):
        op_name = self._op_name if hasattr(self, "_op_name") else self.op_name
        x = args[-1]
        installed[op_name] = x
        if op_name == "silu_and_mul":
            return _oracle_silu_and_mul(x)
        if op_name == "gelu_and_mul":
            return _oracle_gelu_and_mul(x)
        raise AssertionError(f"unexpected op {op_name}")

    # CachedOp stores its name; find the attribute that carries it.
    real_init = CachedOp.__init__

    def rec_init(self, name, *a, **k):
        self._op_name = name
        real_init(self, name, *a, **k)

    monkeypatch.setattr(CachedOp, "__init__", rec_init)
    monkeypatch.setattr(CachedOp, "__call__", fake_call)
    return installed


class TestApplyMoeActivation:
    def _tensors(self, d=8, gated=True):
        inp = torch.randn(4, d * 2 if gated else d)
        out = torch.zeros(4, d)
        return out, inp

    def test_silu_uses_cached_op_and_matches_oracle(self, oracle_ops):
        out, inp = self._tensors()
        result = act_mod.apply_moe_activation(MoEActivation.SILU, out, inp)
        assert result is out
        torch.testing.assert_close(out, _oracle_silu_and_mul(inp))
        assert "silu_and_mul" in oracle_ops

    def test_gelu_uses_cached_op_and_matches_oracle(self, oracle_ops):
        out, inp = self._tensors()
        result = act_mod.apply_moe_activation(MoEActivation.GELU, out, inp)
        assert result is out
        torch.testing.assert_close(out, _oracle_gelu_and_mul(inp))
        assert "gelu_and_mul" in oracle_ops

    def test_silu_with_clamp_delegates_upstream(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            act_mod,
            "upstream_apply_moe_activation",
            lambda activation, output, inp, **kw: (
                calls.append((activation, kw)) or output
            ),
        )
        out, inp = self._tensors()
        cfg = ApplyMoEActivationConfig(clamp_limit=7.0)
        result = act_mod.apply_moe_activation(
            MoEActivation.SILU, out, inp, activation_config=cfg
        )
        assert result is out
        assert calls and calls[0][0] is MoEActivation.SILU
        assert calls[0][1]["activation_config"] is cfg

    def test_input_must_be_2d(self, oracle_ops):
        with pytest.raises(AssertionError, match="Input must be 2D"):
            act_mod.apply_moe_activation(
                MoEActivation.SILU, torch.zeros(1, 4), torch.zeros(1, 2, 4)
            )

    def test_output_must_be_2d(self, oracle_ops):
        with pytest.raises(AssertionError, match="Output must be 2D"):
            act_mod.apply_moe_activation(
                MoEActivation.SILU, torch.zeros(1, 2, 4), torch.zeros(1, 4)
            )

    def test_gated_activation_requires_2x_ratio(self, oracle_ops):
        with pytest.raises(AssertionError, match="2x ratio"):
            act_mod.apply_moe_activation(
                MoEActivation.SILU, torch.zeros(4, 4), torch.zeros(4, 4)
            )

    def test_non_gated_activation_requires_equal_sizes(self, oracle_ops):
        non_gated = next(
            a for a in MoEActivation if not a.is_gated and a is not MoEActivation.SILU
        )
        with pytest.raises(AssertionError, match="equal sizes"):
            act_mod.apply_moe_activation(
                non_gated, torch.zeros(4, 4), torch.zeros(4, 8)
            )

    def test_non_gated_equal_sizes_reach_delegation(self, monkeypatch):
        # A non-gated activation with matching sizes falls through to the
        # upstream delegate (the CachedOp branches only cover SILU/GELU).
        seen = []
        monkeypatch.setattr(
            act_mod,
            "upstream_apply_moe_activation",
            lambda activation, output, inp, **kw: seen.append(1) or output,
        )
        non_gated = next(
            a for a in MoEActivation if not a.is_gated and a is not MoEActivation.SILU
        )
        out = torch.zeros(4, 4)
        inp = torch.zeros(4, 4)
        assert act_mod.apply_moe_activation(non_gated, out, inp, topk_ids=None) is out
        assert seen == [1]
