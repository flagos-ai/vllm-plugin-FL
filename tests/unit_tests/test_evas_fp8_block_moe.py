"""Contract tests for EVAS FP8 block MoE and unquantized MoE provider selection."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import vllm.model_executor.layers.fused_moe.oracle.fp8 as fp8_oracle
import vllm.model_executor.layers.quantization.fp8 as fp8_scheme
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
)
from vllm.platforms import current_platform

import vllm_fl.utils as fl_utils
from vllm_fl.dispatch.backends.vendor.evas.impl.moe.moe import (
    install_evas_fp8_block_moe_selector,
)
from vllm_fl.dispatch.backends.vendor.evas.impl.moe.moe_experts import (
    EvasFP8BlockExperts,
    _evas_unquantized_moe_provider,
    _validate_block_fp8_contract,
)

_BLOCK = 128

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn"),
    reason="installed torch lacks float8_e4m3fn",
)


def _make_config(**kwargs):
    values = {
        "moe_backend": "auto",
        "is_lora_enabled": False,
        "activation": MoEActivation.SILU,
        "moe_parallel_config": SimpleNamespace(
            use_batched_activation_format=False, use_all2all_kernels=False
        ),
    }
    values.update(kwargs)
    return SimpleNamespace(**values)


def _make_contract(E=256, I=512, H=2048, rows=4, topk=8):
    hidden = torch.empty(rows, H, dtype=torch.bfloat16)
    w1 = torch.empty(E, 2 * I, H, dtype=torch.float8_e4m3fn)
    w2 = torch.empty(E, H, I, dtype=torch.float8_e4m3fn)
    w1_scale = torch.empty(E, (2 * I) // _BLOCK, H // _BLOCK, dtype=torch.float32)
    w2_scale = torch.empty(E, H // _BLOCK, I // _BLOCK, dtype=torch.float32)
    topk_weights = torch.empty(rows, topk, dtype=torch.float32)
    topk_ids = torch.empty(rows, topk, dtype=torch.int32)
    quant_config = SimpleNamespace(
        quant_dtype=torch.float8_e4m3fn,
        is_block_quantized=True,
        block_shape=[_BLOCK, _BLOCK],
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        w1_bias=None,
        w2_bias=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
    )
    return {
        "hidden": hidden,
        "w1": w1,
        "w2": w2,
        "topk_weights": topk_weights,
        "topk_ids": topk_ids,
        "quant_config": quant_config,
    }


@pytest.fixture
def lpu_policy(monkeypatch):
    monkeypatch.setattr(fl_utils, "is_oot_enabled", lambda: True)
    monkeypatch.setattr(fl_utils, "use_flaggems_op", lambda *args, **kwargs: True)
    monkeypatch.setattr(current_platform, "device_type", "lpu")
    assert install_evas_fp8_block_moe_selector()


def test_installer_rebinds_both_fp8_modules(lpu_policy):
    marker = "_vllm_fl_evas_fp8_block_moe_v032"
    assert getattr(fp8_oracle.select_fp8_moe_backend, marker, False)
    assert getattr(fp8_scheme.select_fp8_moe_backend, marker, False)


def test_lpu_block_fp8_selects_evas_experts(lpu_policy):
    backend, experts_cls = fp8_scheme.select_fp8_moe_backend(
        _make_config(), kFp8Static128BlockSym, kFp8Dynamic128Sym
    )
    assert backend is fp8_oracle.Fp8MoeBackend.TRITON
    assert experts_cls is EvasFP8BlockExperts


@pytest.fixture
def native_selector(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.evas.patches import _patch_utils

    calls = []
    outcome = {"error": None}

    def delegate(
        config, weight_key=None, activation_key=None, allow_vllm_cutlass=False
    ):
        calls.append((config, weight_key, activation_key, allow_vllm_cutlass))
        if outcome["error"] is not None:
            raise outcome["error"]
        return fp8_oracle.Fp8MoeBackend.NONE, None

    mark = _patch_utils.undo_mark()
    try:
        monkeypatch.setattr(fp8_oracle, "select_fp8_moe_backend", delegate)
        monkeypatch.setattr(fp8_scheme, "select_fp8_moe_backend", delegate)
        assert install_evas_fp8_block_moe_selector()
        yield fp8_scheme.select_fp8_moe_backend, outcome, calls
    finally:
        _patch_utils.undo_to(mark)


def test_non_block_fp8_delegates_to_native_selector(native_selector):
    selector, _, calls = native_selector
    config = _make_config()
    backend, experts_cls = selector(config, None, None)
    assert backend is fp8_oracle.Fp8MoeBackend.NONE
    assert experts_cls is None
    assert calls == [(config, None, None, False)]


def test_explicit_moe_backend_delegates(native_selector):
    selector, outcome, calls = native_selector
    outcome["error"] = ValueError("native selector rejected")
    config = _make_config(moe_backend="triton")
    with pytest.raises(ValueError, match="native selector rejected"):
        selector(config, kFp8Static128BlockSym, kFp8Dynamic128Sym)
    assert calls == [(config, kFp8Static128BlockSym, kFp8Dynamic128Sym, False)]


def test_lora_is_rejected(lpu_policy):
    with pytest.raises(NotImplementedError):
        fp8_scheme.select_fp8_moe_backend(
            _make_config(is_lora_enabled=True),
            kFp8Static128BlockSym,
            kFp8Dynamic128Sym,
        )


def test_batched_activation_format_is_rejected(lpu_policy):
    config = _make_config(
        moe_parallel_config=SimpleNamespace(use_batched_activation_format=True)
    )
    with pytest.raises(ValueError):
        fp8_scheme.select_fp8_moe_backend(
            config, kFp8Static128BlockSym, kFp8Dynamic128Sym
        )


def test_fp8_experts_reject_ignored_gate_parameters_at_init(monkeypatch, lpu_policy):
    _with_provider(monkeypatch, lambda **kwargs: None)
    contract = _make_contract(E=2, I=128, H=128)
    contract["quant_config"].gemm1_clamp_limit = 6.0
    with pytest.raises(ValueError, match="gemm1_alpha/beta/clamp_limit"):
        _make_experts(contract)


def test_fp8_selector_rejects_disabled_provider(monkeypatch, lpu_policy):
    monkeypatch.setattr(fl_utils, "use_flaggems_op", lambda _: False)
    with pytest.raises(RuntimeError, match="requires fused_moe to be enabled"):
        fp8_scheme.select_fp8_moe_backend(
            _make_config(), kFp8Static128BlockSym, kFp8Dynamic128Sym
        )


def test_fp8_selector_rejects_unverified_all2all_layout(lpu_policy):
    config = _make_config(
        moe_parallel_config=SimpleNamespace(
            use_batched_activation_format=False, use_all2all_kernels=True
        )
    )
    with pytest.raises(ValueError, match="all-to-all"):
        fp8_scheme.select_fp8_moe_backend(
            config, kFp8Static128BlockSym, kFp8Dynamic128Sym
        )


def _make_experts(contract):
    config = _make_config(
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
    )
    _, experts_cls = fp8_scheme.select_fp8_moe_backend(
        config, kFp8Static128BlockSym, kFp8Dynamic128Sym
    )
    return experts_cls(config, contract["quant_config"])


def _with_provider(monkeypatch, provider):
    module = ModuleType("flaggems_vllm")
    module.fused_experts_impl = provider
    monkeypatch.setitem(sys.modules, "flaggems_vllm", module)


@pytest.mark.parametrize("provider", [None, lambda *, hidden_states: hidden_states])
def test_incompatible_provider_fails_during_experts_init(
    monkeypatch, lpu_policy, provider
):
    _with_provider(monkeypatch, provider)
    contract = _make_contract(E=2, I=128, H=128)
    with pytest.raises(RuntimeError, match="flaggems_vllm.fused_experts_impl"):
        _make_experts(contract)


def test_apply_uses_provider_bound_during_experts_init(monkeypatch, lpu_policy):
    contract = _make_contract(E=2, I=128, H=128)
    monkeypatch.setenv("VLLM_FL_MOE_FUSE_SILU", "1")

    def provider(*, hidden_states, fuse_silu, use_fp8_w8a8, block_shape, **kwargs):
        assert fuse_silu and use_fp8_w8a8
        assert block_shape == [128, 128]
        assert kwargs["w1_scale"] is contract["quant_config"].w1_scale
        return torch.full_like(hidden_states, 7)

    _with_provider(monkeypatch, provider)
    experts = _make_experts(contract)
    _with_provider(monkeypatch, None)
    output = torch.empty_like(contract["hidden"])
    experts.apply(
        output=output,
        hidden_states=contract["hidden"],
        w1=contract["w1"],
        w2=contract["w2"],
        topk_weights=contract["topk_weights"],
        topk_ids=contract["topk_ids"],
        activation=MoEActivation.SILU,
        global_num_experts=2,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=None,
        workspace2=None,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    assert torch.equal(output, torch.full_like(output, 7))


def _validate_contract(contract, activation=MoEActivation.SILU):
    _validate_block_fp8_contract(
        contract["hidden"],
        contract["w1"],
        contract["w2"],
        contract["topk_weights"],
        contract["topk_ids"],
        activation,
        contract["quant_config"],
    )


def _set_quant_dtype(contract):
    contract["quant_config"].quant_dtype = torch.bfloat16


def _set_block_shape(contract):
    contract["quant_config"].block_shape = [64, _BLOCK]


def _set_wrong_scale_shape(contract):
    contract["quant_config"].w1_scale = torch.empty(256, 8, 15, dtype=torch.float32)


def _set_bf16_weights(contract):
    contract["w1"] = torch.empty(256, 1024, 2048, dtype=torch.bfloat16)


def _set_mismatched_routing(contract):
    contract["topk_ids"] = torch.empty(5, 8, dtype=torch.int32)


@pytest.mark.parametrize(
    "mutate, activation, expected_error",
    [
        pytest.param(lambda c: None, MoEActivation.SILU, None, id="35b-accepted"),
        pytest.param(
            lambda c: None,
            MoEActivation.GELU,
            NotImplementedError,
            id="activation-gate",
        ),
        pytest.param(
            _set_quant_dtype, MoEActivation.SILU, TypeError, id="quant-dtype-gate"
        ),
        pytest.param(
            _set_block_shape, MoEActivation.SILU, ValueError, id="block-shape-gate"
        ),
        pytest.param(
            _set_wrong_scale_shape,
            MoEActivation.SILU,
            ValueError,
            id="wrong-scale-shape",
        ),
        pytest.param(
            _set_bf16_weights, MoEActivation.SILU, TypeError, id="non-fp8-weights"
        ),
        pytest.param(
            _set_mismatched_routing,
            MoEActivation.SILU,
            ValueError,
            id="routing-shape-mismatch",
        ),
    ],
)
def test_block_fp8_contract_gates(mutate, activation, expected_error):
    contract = _make_contract()
    mutate(contract)
    if expected_error is None:
        _validate_contract(contract, activation)
    else:
        with pytest.raises(expected_error):
            _validate_contract(contract, activation)


def test_evas_default_policy_keeps_fused_moe_enabled(monkeypatch):
    monkeypatch.setenv("VLLM_FL_PLATFORM", "evas")
    monkeypatch.setenv("USE_FLAGGEMS", "1")
    monkeypatch.delenv("VLLM_FL_FLAGOS_WHITELIST", raising=False)
    monkeypatch.delenv("VLLM_FL_FLAGOS_BLACKLIST", raising=False)
    monkeypatch.delenv("VLLM_FL_FLAGOS_BLACKLIST_APPEND", raising=False)

    with patch("vllm.platforms.current_platform", SimpleNamespace(vendor_name="evas")):
        assert fl_utils.use_flaggems_op("fused_moe") is True
        assert fl_utils.use_flaggems_op("embedding") is True
        assert fl_utils.use_flaggems_op("constant_pad_nd") is False
        assert fl_utils.use_flaggems_op("chunk_gated_delta_rule_fwd") is False


@pytest.fixture
def fp8_loader(monkeypatch, lpu_policy):
    _with_provider(monkeypatch, lambda **kwargs: kwargs["hidden_states"])
    c = _make_contract(E=2, I=256, H=256)
    layer = torch.nn.Module()
    for name, tensor in (
        ("w13_weight", c["w1"]),
        ("w2_weight", c["w2"]),
        ("w13_weight_scale_inv", c["quant_config"].w1_scale),
        ("w2_weight_scale_inv", c["quant_config"].w2_scale),
    ):
        layer.register_parameter(name, torch.nn.Parameter(tensor, requires_grad=False))
    layer.w13_input_scale = layer.w2_input_scale = None
    layer._expert_routing_tables = lambda: None

    method = object.__new__(fp8_scheme.Fp8MoEMethod)
    method.moe = _make_config(
        has_bias=False,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
    )
    method.moe.moe_parallel_config.use_passthrough_all2all = True
    method.moe.moe_parallel_config.dp_size = 1
    method.fp8_backend, method.experts_cls = fp8_scheme.select_fp8_moe_backend(
        method.moe, kFp8Static128BlockSym, kFp8Dynamic128Sym
    )
    method.block_quant = True
    method.moe_block_shape = [128, 128]
    method.weight_scale_name = "weight_scale_inv"
    method.quant_config = SimpleNamespace(activation_scheme="dynamic")
    monkeypatch.setattr(fp8_scheme, "is_weights_pre_processed", lambda: True)
    return method, layer


@pytest.mark.parametrize(
    "target, invalid, message",
    [
        ("w13_weight", "weight_shape", "incompatible with Gate/Up"),
        ("w2_weight_scale_inv", "scale_shape", "w2_scale must have shape"),
        ("w2_weight", "axis", "invalid split_dim"),
        ("w13_weight_scale_inv", "physical", "incompatible physical shard shapes"),
    ],
)
def test_loader_rejects_invalid_final_placement(
    monkeypatch, fp8_loader, target, invalid, message
):
    method, layer = fp8_loader
    tensor = getattr(layer, target)
    if invalid in ("weight_shape", "scale_shape"):
        setattr(layer, target, torch.nn.Parameter(tensor[:, :-1], requires_grad=False))
    else:
        tensor.split_dim = lambda: 3 if invalid == "axis" else 0
        monkeypatch.setattr(
            torch.ops.lpu,
            "unzip_double_die_tensor",
            lambda tensor: (tensor, tensor),
            raising=False,
        )
    with pytest.raises(ValueError, match=message):
        method.process_weights_after_loading(layer)
    assert method.moe_kernel is None


@pytest.mark.parametrize("native_split", [True, False])
def test_loader_binds_converted_parameters_and_rebinds_on_reload(
    monkeypatch, fp8_loader, native_split
):
    method, layer = fp8_loader
    monkeypatch.setattr(fp8_scheme, "is_weights_pre_processed", lambda: False)
    monkeypatch.setattr(current_platform, "is_fp8_fnuz", lambda: False)
    original = layer.w13_weight
    original.split_dim = lambda: 9

    def convert(**kwargs):
        return tuple(
            kwargs[name].detach().clone()
            for name in ("w13", "w2", "w13_scale", "w2_scale")
        )

    monkeypatch.setattr(fp8_scheme, "convert_to_fp8_moe_kernel_format", convert)
    method.process_weights_after_loading(layer)
    assert layer.w13_weight is not original
    assert method.moe_kernel.fused_experts._loaded_weights[0] is layer.w13_weight

    layer.w13_weight = torch.nn.Parameter(original.detach(), requires_grad=False)
    layer.w13_weight.split_dim = lambda: 0 if native_split else 2

    def unzip(tensor):
        if native_split:
            return tensor.chunk(2, dim=0)
        experts, features, hidden = tensor.shape
        return tensor.reshape(experts, 2, features // 2, hidden).chunk(2, dim=2)

    monkeypatch.setattr(
        torch.ops.lpu,
        "unzip_double_die_tensor",
        unzip,
        raising=False,
    )
    monkeypatch.setattr(fp8_scheme, "is_weights_pre_processed", lambda: True)
    monkeypatch.delenv("VLLM_FL_MOE_FUSE_SILU", raising=False)

    def provider(**kwargs):
        assert kwargs["fuse_silu"] is native_split
        assert kwargs["w1"] is layer.w13_weight
        assert kwargs["w1_scale"] is layer.w13_weight_scale_inv
        return kwargs["hidden_states"]

    _with_provider(monkeypatch, provider)
    method.process_weights_after_loading(layer)
    experts = method.moe_kernel.fused_experts
    c = _make_contract(E=2, I=256, H=256)
    c["hidden"].fill_(1)
    kwargs = dict(
        output=torch.empty_like(c["hidden"]),
        hidden_states=c["hidden"],
        w1=layer.w13_weight,
        w2=layer.w2_weight,
        topk_weights=c["topk_weights"],
        topk_ids=c["topk_ids"],
        activation=MoEActivation.SILU,
        global_num_experts=2,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=None,
        workspace2=None,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    experts.apply(**kwargs)
    assert torch.equal(kwargs["output"], c["hidden"])
    kwargs["w1"] = layer.w13_weight.detach().clone()
    with pytest.raises(ValueError, match="replacement requires post-load binding"):
        experts.apply(**kwargs)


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
