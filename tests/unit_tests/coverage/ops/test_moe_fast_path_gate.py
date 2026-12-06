# Copyright (c) 2026 BAAI. All rights reserved.
"""The TXDA compact-grouped MoE gate: every early-return and the fast path.

The gate is a pure predicate over the deployment arguments; drive it with
a SimpleNamespace platform and a fake flaggems_vllm provider, asserting the
accepted/rejected configuration table from the module's docstring.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("vllm", reason="requires real vllm")

from vllm_fl.ops.fused_moe import fused_moe_utils as fmu  # noqa: E402


def _quant(**kw):
    base = dict(
        use_fp8_w8a8=False,
        use_int8_w8a8=False,
        use_int4_w4a16=False,
        use_int8_w8a16=False,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def _args(**kw):
    base = dict(
        activation="silu",
        apply_router_weight_on_input=False,
        expert_map=None,
        quant_config=_quant(),
        block_shape=None,
        a1_scale=None,
        a2_scale=None,
        w1_bias=None,
        w2_bias=None,
        per_channel_quant=False,
        w1_scale=None,
        w2_scale=None,
        clamp_limit=None,
        alpha=None,
        beta=None,
    )
    base.update(kw)
    return base


@pytest.fixture
def txda_platform(monkeypatch):
    fake_platforms = ModuleType("vllm.platforms")
    fake_platforms.current_platform = SimpleNamespace(device_type="txda")
    monkeypatch.setitem(sys.modules, "vllm.platforms", fake_platforms)
    provider = ModuleType("flaggems_vllm")
    provider.__version__ = "0.1.0"
    provider.fused_experts_impl = object()
    monkeypatch.setitem(sys.modules, "flaggems_vllm", provider)
    return provider


class TestTxdaFusedExpertsImplGate:
    def test_non_txda_returns_none(self, txda_platform, monkeypatch):
        fake_platforms = ModuleType("vllm.platforms")
        fake_platforms.current_platform = SimpleNamespace(device_type="cuda")
        monkeypatch.setitem(sys.modules, "vllm.platforms", fake_platforms)
        assert fmu._txda_fused_experts_impl(**_args()) is None

    def test_non_silu_activation_returns_none(self, txda_platform):
        assert fmu._txda_fused_experts_impl(**_args(activation="gelu")) is None

    def test_router_weight_on_input_returns_none(self, txda_platform):
        assert (
            fmu._txda_fused_experts_impl(**_args(apply_router_weight_on_input=True))
            is None
        )

    def test_expert_map_returns_none(self, txda_platform):
        assert fmu._txda_fused_experts_impl(**_args(expert_map=object())) is None

    @pytest.mark.parametrize(
        "quant_kw",
        [
            dict(use_fp8_w8a8=True),
            dict(use_int8_w8a8=True),
            dict(use_int4_w4a16=True),
        ],
    )
    def test_unsupported_quant_schemes_return_none(self, txda_platform, quant_kw):
        assert (
            fmu._txda_fused_experts_impl(**_args(quant_config=_quant(**quant_kw)))
            is None
        )

    def test_block_shape_or_scales_return_none(self, txda_platform):
        assert fmu._txda_fused_experts_impl(**_args(block_shape=(8, 8))) is None
        assert fmu._txda_fused_experts_impl(**_args(a1_scale=object())) is None
        assert fmu._txda_fused_experts_impl(**_args(a2_scale=object())) is None

    def test_biases_return_none(self, txda_platform):
        assert fmu._txda_fused_experts_impl(**_args(w1_bias=object())) is None
        assert fmu._txda_fused_experts_impl(**_args(w2_bias=object())) is None

    def test_per_channel_quant_returns_none(self, txda_platform):
        assert fmu._txda_fused_experts_impl(**_args(per_channel_quant=True)) is None

    def test_int8_w8a16_requires_both_scales(self, txda_platform):
        args = _args(quant_config=_quant(use_int8_w8a16=True), w1_scale=object())
        assert fmu._txda_fused_experts_impl(**args) is None

    def test_plain_scales_return_none(self, txda_platform):
        assert fmu._txda_fused_experts_impl(**_args(w1_scale=object())) is None

    def test_clamp_limit_returns_none(self, txda_platform):
        assert fmu._txda_fused_experts_impl(**_args(clamp_limit=7.0)) is None

    def test_non_default_alpha_beta_return_none(self, txda_platform):
        assert fmu._txda_fused_experts_impl(**_args(alpha=2.0)) is None
        assert fmu._txda_fused_experts_impl(**_args(beta=1.0)) is None

    def test_default_alpha_beta_pass(self, txda_platform):
        assert (
            fmu._txda_fused_experts_impl(**_args(alpha=1.0, beta=0.0))
            is txda_platform.fused_experts_impl
        )

    def test_happy_path_returns_provider_impl(self, txda_platform):
        result = fmu._txda_fused_experts_impl(**_args())
        assert result is txda_platform.fused_experts_impl

    def test_provider_without_symbol_warns_and_returns_none(
        self, txda_platform, monkeypatch, caplog
    ):
        del txda_platform.fused_experts_impl
        assert fmu._txda_fused_experts_impl(**_args()) is None
        assert any("does not export" in r.message for r in caplog.records)

    def test_provider_import_failure_returns_none(self, txda_platform, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def _blocked(name, *a, **k):
            if name == "flaggems_vllm":
                raise ImportError(name)
            return real_import(name, *a, **k)

        monkeypatch.setattr(builtins, "__import__", _blocked)
        assert fmu._txda_fused_experts_impl(**_args()) is None
