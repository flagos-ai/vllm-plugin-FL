"""Routing tests for the FlagOS unquantized MoE provider."""

import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def _import_fused_moe_utils():
    try:
        from vllm_fl.ops.fused_moe import fused_moe_utils
    except (ImportError, ModuleNotFoundError) as exc:
        return pytest.skip(f"vLLM MoE dependencies unavailable: {exc}")
    return fused_moe_utils


def _oot_platform(*, rocm: bool = False):
    return SimpleNamespace(
        is_cpu=lambda: False,
        is_tpu=lambda: False,
        is_rocm=lambda: rocm,
        is_cuda=lambda: False,
        is_xpu=lambda: False,
        is_out_of_tree=lambda: True,
    )


def _moe_config(backend: str):
    return SimpleNamespace(
        moe_backend=backend,
        is_lora_enabled=False,
        moe_parallel_config=SimpleNamespace(
            dp_size=1,
            use_batched_activation_format=False,
        ),
    )


class _SupportedNativeExperts:
    @staticmethod
    def is_supported_config(*_args, **_kwargs):
        return True, None


@pytest.mark.parametrize(
    "case",
    [
        "enabled",
        "default",
        "legacy",
        "disabled",
        "lora",
        "clamp",
        "quant",
        "weight_only",
        "bias",
        "expert_map",
        "weight_on_input",
        "fp16",
        "other_platform",
    ],
)
def test_musa_fused_experts_opt_in(monkeypatch, case):
    import torch

    module = _import_fused_moe_utils()
    platform = SimpleNamespace(
        device_type="cpu" if case == "other_platform" else "musa",
        is_cuda=lambda: False,
    )
    monkeypatch.setattr(module, "_get_current_platform", lambda: platform)
    monkeypatch.setattr(module, "use_flaggems", lambda: case != "disabled")
    monkeypatch.setenv("VLLM_FL_USE_FLAGGEMS_VLLM", "0" if case == "legacy" else "1")
    if case == "default":
        monkeypatch.delenv("VLLM_FL_MUSA_FUSED_MOE", raising=False)
    else:
        monkeypatch.setenv("VLLM_FL_MUSA_FUSED_MOE", "1")

    dtype = torch.float16 if case == "fp16" else torch.bfloat16
    x = torch.ones((2, 4), dtype=dtype)
    w1 = torch.ones((2, 8, 4), dtype=dtype)
    w2 = torch.ones((2, 4, 4), dtype=dtype)
    weights = torch.ones((2, 1))
    ids = torch.zeros((2, 1), dtype=torch.int32)
    output = torch.zeros_like(x)
    package = types.ModuleType("flaggems_vllm")
    fused = package.fused_experts_impl = Mock(return_value=x)
    monkeypatch.setitem(sys.modules, "flaggems_vllm", package)

    class StagedPath(Exception):
        pass

    experts = SimpleNamespace(
        _lora_context=object() if case == "lora" else None,
        quant_config=SimpleNamespace(
            gemm1_clamp_limit=1.0 if case == "clamp" else None,
            is_quantized=case == "quant",
            weight_quant_dtype=torch.int8 if case == "weight_only" else None,
            use_int4_w4a16=False,
        ),
        w1_bias=x if case == "bias" else None,
        w2_bias=None,
        moe_problem_size=Mock(side_effect=StagedPath),
    )

    def apply():
        module.TritonExpertsFL.apply(
            experts,
            output,
            x,
            w1,
            w2,
            weights,
            ids,
            module.MoEActivation.SILU,
            2,
            ids if case == "expert_map" else None,
            None,
            None,
            x,
            x,
            None,
            case == "weight_on_input",
        )

    if case == "enabled":
        apply()
        fused.assert_called_once_with(
            x, w1, w2, weights, ids, activation="silu", global_num_experts=2
        )
        torch.testing.assert_close(output, x)
    else:
        with pytest.raises(StagedPath):
            apply()
        fused.assert_not_called()


@pytest.mark.parametrize("vendor", ["nvidia", "kunlunxin"])
@pytest.mark.parametrize("use_fused_package", [False, True])
def test_experts_apply_resolves_platform_before_vendor_dispatch(
    monkeypatch, vendor, use_fused_package
):
    """Exercise the execution entry, including a vendor added after import."""
    import flag_gems
    import torch

    module = _import_fused_moe_utils()
    monkeypatch.setattr(
        module,
        "_get_current_platform",
        lambda: SimpleNamespace(vendor_name=vendor, is_cuda=lambda: vendor == "nvidia"),
    )
    result = torch.full((2, 4), 7.0)
    nvidia = Mock(return_value=result)
    kunlunxin = Mock(return_value=result)
    monkeypatch.setenv("VLLM_FL_USE_FLAGGEMS_VLLM", "1" if use_fused_package else "0")
    monkeypatch.setattr(flag_gems, "fused_experts_impl", nvidia)
    fused_package = types.ModuleType("flaggems_vllm")
    fused_package.fused_experts_impl = nvidia
    monkeypatch.setitem(sys.modules, "flaggems_vllm", fused_package)
    name = "vllm_fl.dispatch.backends.vendor.kunlunxin.impl.fused_moe.fused_moe"
    backend = types.ModuleType(name)
    backend.fused_experts_impl = kunlunxin
    monkeypatch.setitem(sys.modules, name, backend)
    experts = SimpleNamespace(
        _lora_context=None,
        gemm1_clamp_limit=None,
        quant_config=SimpleNamespace(
            gemm1_clamp_limit=None,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
        ),
        per_act_token_quant=False,
        w1_scale=None,
        w2_scale=None,
        block_shape=None,
        w1_bias=None,
        w2_bias=None,
    )
    output = torch.zeros_like(result)
    module.TritonExpertsFL.apply(
        experts,
        output,
        result,
        result,
        result,
        result,
        result,
        module.MoEActivation.SILU,
        2,
        None,
        None,
        None,
        result,
        result,
        None,
        False,
    )
    torch.testing.assert_close(output, result)
    selected, other = (nvidia, kunlunxin) if vendor == "nvidia" else (kunlunxin, nvidia)
    selected.assert_called_once()
    assert selected.call_args.kwargs["activation"] == "silu"
    other.assert_not_called()


@pytest.mark.parametrize("backend", ["auto", "triton"])
def test_fl_provider_uses_flaggems_experts_for_auto_and_triton(monkeypatch, backend):
    fused_moe_utils = _import_fused_moe_utils()
    monkeypatch.setattr(fused_moe_utils, "_get_current_platform", _oot_platform)
    monkeypatch.setattr(fused_moe_utils, "use_flaggems", lambda: True)

    selected_backend, experts_cls = fused_moe_utils.select_unquantized_moe_backend_oot(
        _moe_config(backend),
        prefer_flaggems_experts=True,
    )

    assert selected_backend is fused_moe_utils.UnquantizedMoeBackend.TRITON
    assert experts_cls is fused_moe_utils.TritonExpertsFL


def test_explicit_non_triton_backend_remains_authoritative(monkeypatch):
    fused_moe_utils = _import_fused_moe_utils()
    monkeypatch.setattr(fused_moe_utils, "_get_current_platform", _oot_platform)
    monkeypatch.setattr(fused_moe_utils, "use_flaggems", lambda: True)
    monkeypatch.setattr(
        fused_moe_utils,
        "map_unquantized_backend",
        lambda _name: fused_moe_utils.UnquantizedMoeBackend.AITER,
    )
    monkeypatch.setattr(
        fused_moe_utils,
        "backend_to_kernel_cls",
        lambda _backend: _SupportedNativeExperts,
    )

    selected_backend, experts_cls = fused_moe_utils.select_unquantized_moe_backend_oot(
        _moe_config("aiter"),
        prefer_flaggems_experts=True,
    )

    assert selected_backend is fused_moe_utils.UnquantizedMoeBackend.AITER
    assert experts_cls is _SupportedNativeExperts


def test_native_oracle_does_not_reenable_flaggems_experts(monkeypatch):
    fused_moe_utils = _import_fused_moe_utils()
    monkeypatch.setattr(fused_moe_utils, "_get_current_platform", _oot_platform)
    monkeypatch.setattr(fused_moe_utils, "use_flaggems", lambda: True)
    monkeypatch.setattr(
        fused_moe_utils,
        "map_unquantized_backend",
        lambda _name: fused_moe_utils.UnquantizedMoeBackend.TRITON,
    )
    monkeypatch.setattr(
        fused_moe_utils,
        "backend_to_kernel_cls",
        lambda _backend: _SupportedNativeExperts,
    )

    selected_backend, experts_cls = fused_moe_utils.select_unquantized_moe_backend_oot(
        _moe_config("triton")
    )

    assert selected_backend is fused_moe_utils.UnquantizedMoeBackend.TRITON
    assert experts_cls is _SupportedNativeExperts


def test_factory_patch_rewrites_already_bound_model_symbol(monkeypatch):
    import vllm.model_executor.layers.fused_moe as fused_moe_pkg
    import vllm.model_executor.layers.fused_moe.layer as fused_moe_layer

    from vllm_fl.ops import custom_ops

    native_factory = object()
    fake_model = types.ModuleType("vllm.model_executor.models._fl_moe_test")
    fake_model.FusedMoE = native_factory
    monkeypatch.setitem(sys.modules, fake_model.__name__, fake_model)
    monkeypatch.setattr(fused_moe_layer, "FusedMoE", native_factory)
    monkeypatch.setattr(fused_moe_pkg, "FusedMoE", native_factory)

    custom_ops._patch_fused_moe_factory()

    assert fake_model.FusedMoE is custom_ops.FusedMoEFL
    assert fused_moe_layer.FusedMoE is custom_ops.FusedMoEFL
    assert fused_moe_pkg.FusedMoE is custom_ops.FusedMoEFL


@pytest.mark.parametrize(
    ("whitelist", "blacklist", "expect_fl_factory"),
    [
        (None, [], True),
        (["fused_moe"], [], True),
        (["rms_norm"], [], False),
        (None, ["fused_moe"], False),
    ],
)
def test_fused_moe_factory_obeys_oot_policy(
    monkeypatch, whitelist, blacklist, expect_fl_factory
):
    try:
        from vllm_fl import utils
        from vllm_fl.ops import custom_ops
    except (ImportError, ModuleNotFoundError) as exc:
        return pytest.skip(f"vLLM OOT dependencies unavailable: {exc}")

    patch_factory = Mock()
    patch_oracle = Mock()
    monkeypatch.setattr(custom_ops, "_patch_fused_moe_factory", patch_factory)
    monkeypatch.setattr(custom_ops, "_patch_unquantized_moe_oracle", patch_oracle)
    monkeypatch.setattr(custom_ops, "OOT_OPS", {})
    monkeypatch.setattr(utils, "is_oot_enabled", lambda: True)
    monkeypatch.setattr(utils, "get_oot_whitelist", lambda: whitelist)
    monkeypatch.setattr(utils, "get_oot_blacklist", lambda: blacklist)

    custom_ops.register_oot_ops()

    if expect_fl_factory:
        patch_factory.assert_called_once_with()
        patch_oracle.assert_called_once_with(prefer_flaggems_experts=True)
    else:
        patch_factory.assert_not_called()
        patch_oracle.assert_called_once_with(prefer_flaggems_experts=False)
    return None
