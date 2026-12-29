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


@pytest.mark.parametrize(
    "vendor, masked_id",
    [("nvidia", -1), ("metax", -1), ("kunlunxin", 0), ("ascend", 0), ("other", 0)],
)
def test_grouped_router_masks_padded_rows(monkeypatch, vendor, masked_id):
    import vllm.platforms as platforms

    monkeypatch.setattr(
        platforms, "current_platform", SimpleNamespace(vendor_name=vendor)
    )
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
    assert (w[1] == 0).all() and (i[1] == masked_id).all()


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


@pytest.mark.parametrize(
    "case", ["standard", "disabled", "batched", "unsupported", "requantize"]
)
def test_w8a8_cuda_selector(monkeypatch, cuda_oracle, case):
    import vllm.platforms as platforms
    from vllm.model_executor.layers.fused_moe.experts import triton_moe
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kInt8DynamicTokenSym,
        kInt8StaticChannelSym,
    )

    from vllm_fl.quantization.w8a8 import moe as adapter
    from vllm_fl.quantization.w8a8.moe_experts import FlagGemsW8A8Experts

    config, native = cuda_oracle
    config.is_act_and_mul = True
    config.moe_parallel_config = SimpleNamespace()
    config.has_hash_routing = config.require_decomposed_backend = False
    config.require_partial_expert_execution = config.require_routing_replay_capture = (
        False
    )
    config.routing_method = config.router_logits_dtype = None
    config.hidden_dim, config.has_bias, config.num_experts = 2048, False, 256
    if case == "disabled":
        monkeypatch.setattr(utils, "use_flaggems_op", lambda _: False)
    if case == "batched":
        config.activation_format = FusedMoEActivationFormat.BatchedExperts

    platform = SimpleNamespace(
        vendor_name="nvidia",
        is_cuda=lambda: True,
        is_cuda_alike=lambda: True,
        has_device_capability=lambda _: case != "unsupported",
        is_rocm=lambda: False,
        is_xpu=lambda: False,
        supports_fp8=lambda: True,
    )
    monkeypatch.setattr(platforms, "current_platform", platform)
    monkeypatch.setattr(triton_moe, "current_platform", platform)
    source = object() if case == "requantize" else None
    oracle = SimpleNamespace(
        select_int8_moe_backend=native,
        Int8MoeBackend=SimpleNamespace(TRITON="triton"),
        Int8MoEKernelOracle=SimpleNamespace(
            maybe_skip_for_requantization_source=lambda: source
        ),
    )
    # Mock instances produce truthy attributes for any unknown selector marker.
    setattr(native, adapter._ADAPTER_MARKER, False)
    scheme = SimpleNamespace()
    modules = {adapter._ORACLE_MODULE: oracle, adapter._SCHEME_MODULE: scheme}
    monkeypatch.setattr(adapter, "import_module", modules.__getitem__)
    assert adapter.install_fl_w8a8_moe_selector()
    assert scheme.select_int8_moe_backend is oracle.select_int8_moe_backend
    keys = dict(weight_key=kInt8StaticChannelSym, activation_key=kInt8DynamicTokenSym)
    result = scheme.select_int8_moe_backend(config, **keys)
    if case == "standard":
        assert result == ("triton", FlagGemsW8A8Experts)
    elif case == "requantize":
        assert result is source
    else:
        native.assert_called_once_with(config, **keys)
        assert result is native.return_value
        return
    native.assert_not_called()


def test_cuda_int8_linear_uses_native_candidates(monkeypatch):
    from vllm.model_executor.kernels import linear
    from vllm.platforms import PlatformEnum

    from vllm_fl.quantization.w8a8 import linear as adapter

    registry = {
        PlatformEnum.CUDA: list(linear._POSSIBLE_INT8_KERNELS[PlatformEnum.CUDA])
    }
    original = registry[PlatformEnum.CUDA].copy()
    adapter.register_fl_w8a8_linear_kernel(registry)
    assert registry[PlatformEnum.CUDA] == original
    assert adapter.FLW8A8DynamicLinearKernel not in original
    monkeypatch.setattr(
        linear, "current_platform", SimpleNamespace(_enum=PlatformEnum.CUDA)
    )
    monkeypatch.setattr(
        linear, "is_supported_and_can_implement_kernel", lambda *_: (True, None)
    )
    selected = linear.choose_scaled_mm_linear_kernel(
        adapter.Int8LinearLayerConfig(
            is_channelwise=True, is_static_input_scheme=False, input_symmetric=True
        ),
        registry,
        compute_capability=90,
        quantization="int8",
    )
    assert selected is original[0]


@pytest.mark.parametrize("vendor", ["other_cuda", "kunlunxin", "ascend"])
@pytest.mark.parametrize(
    "field",
    [
        "swiglu_limit",
        "swiglu_alpha",
        "swiglu_beta",
        "activation_situ_beta",
        "activation_situ_linear_beta",
        "activation",
    ],
)
def test_w8a8_unsupported_activation_uses_native_oracle(
    monkeypatch, cuda_oracle, vendor, field
):
    import vllm.platforms as platforms

    from vllm_fl.quantization.w8a8 import moe as adapter

    if vendor == "ascend" and field == "swiglu_limit":
        # Clamp is implemented by Ascend. Exercise a combined override instead.
        cuda_oracle[0].swiglu_alpha = 2.0
    config, native = cuda_oracle
    setattr(config, field, MoEActivation.GELU if field == "activation" else 2.0)
    monkeypatch.setattr(
        platforms, "current_platform", SimpleNamespace(vendor_name=vendor)
    )
    setattr(native, adapter._ADAPTER_MARKER, False)
    oracle = SimpleNamespace(select_int8_moe_backend=native)
    scheme = SimpleNamespace()
    monkeypatch.setattr(
        adapter,
        "import_module",
        {adapter._ORACLE_MODULE: oracle, adapter._SCHEME_MODULE: scheme}.__getitem__,
    )
    adapter.install_fl_w8a8_moe_selector()
    assert scheme.select_int8_moe_backend(config) is native.return_value
    native.assert_called_once_with(config, weight_key=None, activation_key=None)
