# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
import pytest
import torch


@pytest.mark.parametrize("reuse", [True, False])
def test_expert_output_policy_is_stable_across_calls(monkeypatch, reuse):
    from types import SimpleNamespace

    import vllm_fl.dispatch as dispatch
    from vllm_fl.quantization.w8a8 import moe_experts as module

    config = SimpleNamespace(
        use_int8_w8a8=True,
        per_act_token_quant=True,
        block_shape=None,
        w1_scale=torch.ones(1, 8, 1),
        w2_scale=torch.ones(1, 4, 1),
        w1_bias=None,
        w2_bias=None,
    )
    cls = module.FlagGemsW8A8Experts
    monkeypatch.setattr(
        cls, "quant_config", property(lambda self: config), raising=False
    )
    monkeypatch.setattr(
        cls,
        "activation_config",
        property(lambda self: SimpleNamespace(clamp_limit=10.0)),
        raising=False,
    )
    reads = []
    monkeypatch.setattr(
        module, "_reuse_experts_output", lambda: reads.append(1) or reuse
    )
    destinations = []

    def provider(name, **kwargs):
        out = kwargs.get("output")
        destinations.append(out)
        if out is None:
            return torch.full_like(kwargs["hidden_states"], 3)
        return out.fill_(3)

    monkeypatch.setattr(dispatch, "call_op", provider)
    experts = object.__new__(cls)
    hidden = torch.ones(2, 4)
    output = torch.empty_like(hidden)
    for _ in range(2):
        experts.apply(
            output,
            hidden,
            torch.ones(1, 8, 4, dtype=torch.int8),
            torch.ones(1, 4, 4, dtype=torch.int8),
            torch.ones(2, 1),
            torch.zeros(2, 1, dtype=torch.int64),
            module.MoEActivation.SILU,
            1,
            None,
            None,
            None,
            torch.empty(0),
            torch.empty(0),
            None,
            False,
        )
        assert torch.equal(output, torch.full_like(hidden, 3))
    assert len(reads) == 1
    assert (
        all(x is output for x in destinations)
        if reuse
        else destinations == [None, None]
    )


def _call_experts(module, hidden, output):
    return module.w8a8_moe_experts(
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
        global_num_experts=1,
        clamp_limit=10.0,
        output=output,
    )


@pytest.mark.parametrize("layout", ["distinct", "alias", "strided"])
def test_provider_selects_output_before_execution(monkeypatch, layout):
    from vllm_fl.dispatch.backends.flaggems.impl import w8a8_moe as module

    hidden = torch.empty(4, 4)
    output = (
        torch.empty_like(hidden)
        if layout == "distinct"
        else hidden
        if layout == "alias"
        else torch.empty_like(hidden).t()
    )
    seen = []

    def provider(*, output=None, **kwargs):
        seen.append(output)
        return output

    monkeypatch.setattr(module, "_clamped_experts", lambda: provider)
    _call_experts(module, hidden, output)
    assert seen == ([output] if layout == "distinct" else [None])


def test_older_provider_keeps_return_then_copy_contract(monkeypatch):
    from vllm_fl.dispatch.backends.flaggems.impl import w8a8_moe as module

    sentinel = object()
    seen = []

    def provider(**kwargs):
        seen.append(kwargs)
        return sentinel

    monkeypatch.setattr(module, "_clamped_experts", lambda: provider)
    result = _call_experts(module, torch.empty(4, 4), torch.empty(4, 4))
    assert result is sentinel and "output" not in seen[0]
