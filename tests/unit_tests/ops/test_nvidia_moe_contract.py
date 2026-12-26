# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEActivationFormat

from vllm_fl import utils
from vllm_fl.ops.fused_moe import fused_moe_utils as moe, router
from vllm_fl.quantization.w8a8.moe import _uses_standard_layout

if not hasattr(FusedMoEActivationFormat, "PaddedStandard"):
    pytest.skip("Requires the vLLM 0.36 MoE layouts", allow_module_level=True)


@pytest.fixture
def cuda_oracle(monkeypatch):
    platform = SimpleNamespace(vendor_name="nvidia", is_tpu=lambda: False)
    monkeypatch.setattr(moe, "current_platform", platform)
    native = Mock(return_value=("native", object()))
    monkeypatch.setattr(moe, "_native_unquantized_selector", native)
    monkeypatch.setattr(utils, "get_oot_blacklist", lambda: [])
    monkeypatch.setattr(utils, "use_flaggems_op", lambda op: op == "fused_moe")
    monkeypatch.delenv("VLLM_FL_OOT_WHITELIST", raising=False)
    monkeypatch.setenv("VLLM_FL_OOT_ENABLED", "1")
    monkeypatch.setenv("VLLM_FL_PREFER_ENABLED", "1")
    config = SimpleNamespace(
        activation_format=FusedMoEActivationFormat.Standard,
        activation=MoEActivation.SILU,
        is_lora_enabled=False,
        moe_backend="auto",
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
    )
    monkeypatch.setattr(
        moe.TritonExpertsFL, "is_supported_config", Mock(return_value=(True, None))
    )
    return config, native


@pytest.mark.parametrize(
    "change",
    [
        {"activation": MoEActivation.GELU},
        {"swiglu_limit": 7.0},
        {"swiglu_alpha": 1.7},
        {"swiglu_beta": 0.1},
        {"is_lora_enabled": True},
        {"moe_backend": "flashinfer_cutlass"},
        {"activation_format": FusedMoEActivationFormat.BatchedExperts},
        {"activation_format": FusedMoEActivationFormat.PaddedStandard},
    ],
)
def test_cuda_respects_moe_contract(cuda_oracle, change):
    config, native = cuda_oracle
    assert moe.select_unquantized_moe_backend_oot(config)[1] is moe.TritonExpertsFL
    native.assert_not_called()
    vars(config).update(change)
    assert moe.select_unquantized_moe_backend_oot(config) == native.return_value
    native.assert_called_once_with(config)


@pytest.mark.parametrize("policy", ["disabled", "whitelist", "blacklist", "flagos"])
def test_cuda_moe_policy(cuda_oracle, monkeypatch, policy):
    config, native = cuda_oracle
    if policy == "disabled":
        monkeypatch.setenv("VLLM_FL_OOT_ENABLED", "0")
    elif policy == "whitelist":
        monkeypatch.setenv("VLLM_FL_OOT_WHITELIST", "rms_norm")
    elif policy == "blacklist":
        monkeypatch.setattr(utils, "get_oot_blacklist", lambda: ["fused_moe"])
    else:
        monkeypatch.setattr(utils, "use_flaggems_op", lambda op: False)
    assert moe.select_unquantized_moe_backend_oot(config) == native.return_value
    native.assert_called_once_with(config)


@pytest.mark.parametrize("layout", list(FusedMoEActivationFormat))
def test_w8a8_requires_standard_layout(layout):
    cfg = SimpleNamespace(activation_format=layout)
    assert _uses_standard_layout(cfg) == (layout == FusedMoEActivationFormat.Standard)


def test_grouped_router_masks_padded_rows(monkeypatch):
    weights = torch.tensor([[0.7, 0.3], [0.6, 0.4]])
    ids = torch.tensor([[0, 3], [1, 2]], dtype=torch.int32)
    monkeypatch.setattr(router, "_fl_grouped_topk", lambda **kw: (weights, ids))
    monkeypatch.setattr(router.rocm_aiter_ops, "is_fused_moe_enabled", lambda: False)
    monkeypatch.setattr(
        router, "_get_padding_mask", lambda n: torch.tensor([False, True])
    )
    config = SimpleNamespace(
        num_expert_group=2,
        topk_group=1,
        top_k=2,
        scoring_func="softmax",
        renormalize=True,
        routed_scaling_factor=1.0,
        e_score_correction_bias=None,
        masks_padding=True,
    )
    w, i = router.GroupedTopKRouterFL._compute_routing(
        config, torch.empty(2, 8), torch.empty(2, 4), torch.int32
    )
    torch.testing.assert_close(w[0], weights[0])
    torch.testing.assert_close(i[0], ids[0])
    assert (w[1] == 0).all() and (i[1] == -1).all()


@pytest.mark.parametrize("preweighted", [False, True])
def test_fused_routes_preserve_original_tensors(preweighted):
    from vllm_fl.ops.fused_moe.provider_inputs import prepare_fused_routes

    ids = torch.tensor([[2], [-1]], dtype=torch.int32)
    weights = torch.tensor([[0.3], [0.8]])
    w, i = prepare_fused_routes(weights, ids, preweighted)
    torch.testing.assert_close(w, torch.tensor([[1.0 if preweighted else 0.3], [0.0]]))
    assert i.tolist() == [[2], [0]]
    assert ids.tolist() == [[2], [-1]]
    torch.testing.assert_close(weights, torch.tensor([[0.3], [0.8]]))


def test_cuda_respects_unsupported_triton_config(cuda_oracle):
    config, native = cuda_oracle
    moe.TritonExpertsFL.is_supported_config.return_value = (False, "too many experts")
    assert moe.select_unquantized_moe_backend_oot(config) == native.return_value


def test_cuda_preserves_requantization_source(cuda_oracle, monkeypatch):
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoEKernelOracle,
    )

    config, native = cuda_oracle
    source = object()
    monkeypatch.setattr(
        UnquantizedMoEKernelOracle,
        "maybe_skip_for_requantization_source",
        Mock(return_value=source),
    )
    assert moe.select_unquantized_moe_backend_oot(config) is source
    native.assert_not_called()
