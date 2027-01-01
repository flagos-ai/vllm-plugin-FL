# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Exercise both sides of the measured MCTlass G2 interval."""

from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def provider(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.metax.impl import w8a8_moe_sdk as sdk

    options = dict(gemm1="triton", gemm2="mctlass", min_tokens=16, max_tokens=128)
    monkeypatch.setattr(sdk, "get_effective_config", lambda: {"moe_sdk": options})
    sdk._choices.cache_clear()
    yield sdk, options
    sdk._choices.cache_clear()


@pytest.mark.parametrize("rows", [15, 16, 64, 128, 129, 2048])
def test_sdk_interval_and_execution_error(provider, monkeypatch, rows):
    from importlib import import_module

    module = import_module("flaggems_vllm.ops.fused_moe")
    sdk, _ = provider
    calls = []

    def launch(**kwargs):
        calls.append(kwargs["gemm_backend"])
        raise RuntimeError("injected launch failure")

    monkeypatch.setattr(module, "fused_experts_impl", launch)
    hidden = SimpleNamespace(dtype=torch.bfloat16, shape=(rows, 4096))
    with pytest.raises(RuntimeError, match="injected launch failure"):
        sdk.w8a8_moe_experts(
            hidden_states=hidden,
            w1=None,
            w2=None,
            topk_weights=None,
            topk_ids=None,
            w1_scale=None,
            w2_scale=None,
            w1_bias=None,
            w2_bias=None,
            expert_map=None,
            apply_router_weight_on_input=False,
            activation="silu",
            global_num_experts=288,
            clamp_limit=10.0,
        )
    assert calls == [("triton", "mctlass" if 16 <= rows <= 128 else "triton")]


@pytest.mark.parametrize(
    "key,value", [("min_tokens", 1), ("max_tokens", 129), ("gemm1", "mctlass")]
)
def test_reject_unqualified_sdk_profile(provider, key, value):
    sdk, config = provider
    config[key] = value
    with pytest.raises(ValueError):
        sdk._choices()
