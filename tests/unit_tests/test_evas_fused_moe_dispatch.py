# Copyright (c) 2026 BAAI. All rights reserved.
"""EVAS unquantized MoE provider selection (policy + capability checks)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_fl.dispatch.backends.vendor.evas.impl.moe.moe_experts import (
    _evas_unquantized_moe_provider,
)


def test_evas_provider_rejects_unsupported_activation():
    with pytest.raises(ValueError, match="activation='silu' only"):
        _evas_unquantized_moe_provider(MoEActivation.GELU)


def test_evas_provider_respects_dispatch_policy(monkeypatch):
    import vllm_fl.utils as utils

    monkeypatch.setattr(utils, "use_flaggems_op", lambda _name: False)
    with pytest.raises(RuntimeError, match="requires fused_moe to be enabled"):
        _evas_unquantized_moe_provider(MoEActivation.SILU)


def test_evas_provider_returns_callable_when_policy_allows(monkeypatch):
    import flaggems_vllm

    import vllm_fl.utils as utils

    sentinel = lambda *a, **k: None
    monkeypatch.setattr(utils, "use_flaggems_op", lambda name: name == "fused_moe")
    monkeypatch.setattr(flaggems_vllm, "fused_experts_impl", sentinel)
    assert _evas_unquantized_moe_provider(MoEActivation.SILU) is sentinel


def test_evas_provider_requires_callable_entry(monkeypatch):
    import flaggems_vllm

    import vllm_fl.utils as utils

    monkeypatch.setattr(utils, "use_flaggems_op", lambda _name: True)
    monkeypatch.setattr(flaggems_vllm, "fused_experts_impl", 1)
    with pytest.raises(RuntimeError, match="not callable"):
        _evas_unquantized_moe_provider(MoEActivation.SILU)


@pytest.fixture
def evas_selection(monkeypatch):
    import vllm_fl.utils as utils
    from vllm_fl.ops.fused_moe import fused_moe_utils as compatibility

    monkeypatch.setattr(
        compatibility.current_platform, "vendor_name", "evas", raising=False
    )
    monkeypatch.setattr(compatibility.current_platform, "is_tpu", lambda: False)
    monkeypatch.setattr(compatibility.current_platform, "device_type", "lpu")
    monkeypatch.setattr(utils, "use_flaggems_op", lambda _: True)
    return SimpleNamespace(
        moe_backend="auto",
        is_lora_enabled=False,
        activation=MoEActivation.SILU,
        moe_parallel_config=SimpleNamespace(use_batched_activation_format=False),
        swiglu_alpha=None,
        swiglu_beta=None,
        swiglu_limit=None,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
    )


@pytest.mark.parametrize(
    "case",
    ["missing", "incompatible", "disabled", "oot-disabled", "oot-denied", "compatible"],
)
def test_evas_unquantized_provider_is_bound_during_initialization(
    monkeypatch, evas_selection, case
):
    import sys
    from types import ModuleType

    from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG

    import vllm_fl.utils as utils
    from vllm_fl.ops.fused_moe.fused_moe_utils import select_unquantized_moe_backend_oot

    module = ModuleType("flaggems_vllm")
    if case == "incompatible":
        module.fused_experts_impl = lambda: None
    elif case != "missing":
        module.fused_experts_impl = lambda *args, **kwargs: torch.full_like(args[0], 3)
    if case == "disabled":
        monkeypatch.setattr(utils, "use_flaggems_op", lambda _: False)
    elif case == "oot-disabled":
        monkeypatch.setenv("VLLM_FL_OOT_ENABLED", "0")
    elif case == "oot-denied":
        monkeypatch.delenv("VLLM_FL_OOT_WHITELIST", raising=False)
        monkeypatch.setenv("VLLM_FL_OOT_BLACKLIST", "fused_moe")
    monkeypatch.setitem(sys.modules, "flaggems_vllm", module)

    def initialize():
        _, cls = select_unquantized_moe_backend_oot(evas_selection)
        return cls(evas_selection, FUSED_MOE_UNQUANTIZED_CONFIG)

    if case != "compatible":
        with pytest.raises(RuntimeError, match="fused_moe|fused_experts_impl"):
            initialize()
        return
    experts = initialize()
    monkeypatch.delitem(sys.modules, "flaggems_vllm")
    hidden = torch.ones((1, 4), dtype=torch.bfloat16)
    output = torch.empty_like(hidden)
    experts.apply(
        output,
        hidden,
        None,
        None,
        None,
        None,
        MoEActivation.SILU,
        1,
        None,
        None,
        None,
        None,
        None,
        None,
        False,
    )
    assert torch.equal(output, torch.full_like(hidden, 3))
