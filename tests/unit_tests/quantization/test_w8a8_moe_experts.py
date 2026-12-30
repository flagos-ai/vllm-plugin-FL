# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_fl.dispatch import SelectionPolicy, policy_context
from vllm_fl.dispatch.capabilities import get_flaggems_operator
from vllm_fl.ops.fused_moe import fused_moe
from vllm_fl.quantization.w8a8 import dynamic_per_token_quant_int8, moe_experts


def _apply_arguments():
    hidden_states = torch.ones((2, 4), dtype=torch.bfloat16)
    return {
        "output": torch.empty_like(hidden_states),
        "hidden_states": hidden_states,
        "w1": torch.ones((2, 8, 4), dtype=torch.int8),
        "w2": torch.ones((2, 4, 4), dtype=torch.int8),
        "topk_weights": torch.ones((2, 1), dtype=torch.float32),
        "topk_ids": torch.zeros((2, 1), dtype=torch.int64),
        "activation": MoEActivation.SILU,
        "global_num_experts": 2,
        "expert_map": None,
        "a1q_scale": None,
        "a2_scale": None,
        "workspace13": torch.empty(0),
        "workspace2": torch.empty(0),
        "expert_tokens_meta": None,
        "apply_router_weight_on_input": False,
    }


def _quant_config():
    return SimpleNamespace(
        use_int8_w8a8=True,
        per_act_token_quant=True,
        block_shape=None,
        w1_scale=torch.ones((2, 8, 1), dtype=torch.float32),
        w2_scale=torch.ones((2, 4, 1), dtype=torch.float32),
        w1_bias=None,
        w2_bias=None,
    )


@pytest.mark.parametrize(
    "experts_cls",
    [
        moe_experts.FlagGemsW8A8Experts,
        moe_experts.VllmFunctionalW8A8Experts,
    ],
)
def test_functional_experts_defer_activation_quantization(experts_cls):
    instance = SimpleNamespace()
    assert experts_cls.expects_unquantized_inputs.fget(instance) is True


def test_vllm_functional_experts_changes_the_triton_input_contract():
    instance = SimpleNamespace(_lora_context=None)

    assert moe_experts.TritonExperts.expects_unquantized_inputs.fget(instance) is False
    assert (
        moe_experts.VllmFunctionalW8A8Experts.expects_unquantized_inputs.fget(instance)
        is True
    )


@pytest.mark.parametrize(
    "parameters",
    [{}, {"swiglu_limit": None, "swiglu_alpha": None, "swiglu_beta": None}],
)
def test_native_fallback_preserves_original_config_without_activation_parameters(
    monkeypatch,
    parameters,
):
    original = _quant_config()
    config = SimpleNamespace(**parameters)
    calls = []

    def init(self, moe_config, quant_config):
        calls.append((moe_config, quant_config))

    monkeypatch.setattr(moe_experts.TritonExperts, "__init__", init)
    instance = moe_experts.VllmFunctionalW8A8Experts(config, original)
    assert calls[0][0] is config
    assert calls[0][1] is original
    assert instance._use_modular is False


def test_modular_fallback_copies_activation_parameters(monkeypatch):
    from vllm.model_executor.layers.fused_moe.config import int8_w8a8_moe_quant_config

    original = int8_w8a8_moe_quant_config(
        w1_scale=torch.ones((2, 8, 1)),
        w2_scale=torch.ones((2, 4, 1)),
        a1_scale=None,
        a2_scale=None,
        per_act_token_quant=True,
    )
    config = SimpleNamespace(swiglu_limit=7.0, swiglu_alpha=1.702, swiglu_beta=1.0)
    calls = []

    def init(self, moe_config, quant_config):
        calls.append((moe_config, quant_config))

    monkeypatch.setattr(moe_experts.TritonExperts, "__init__", init)
    moe_experts.VllmFunctionalW8A8Experts(config, original)
    forwarded = calls[0][1]
    assert calls[0][0] is config
    assert forwarded is not original
    assert forwarded.gemm1_clamp_limit == 7.0
    assert forwarded.gemm1_alpha == 1.702
    assert forwarded.gemm1_beta == 1.0
    assert forwarded.use_int8_w8a8 and forwarded.per_act_token_quant
    assert original.gemm1_clamp_limit is None
    assert original.gemm1_alpha is None
    assert original.gemm1_beta is None


def test_vllm_functional_experts_call_only_native_vllm(monkeypatch):
    calls = []

    def fake_vllm_fused_experts(**kwargs):
        calls.append(kwargs)
        return torch.full_like(kwargs["hidden_states"], 2)

    monkeypatch.setattr(
        moe_experts,
        "_vllm_fused_experts",
        fake_vllm_fused_experts,
    )
    monkeypatch.setattr(
        fused_moe,
        "fused_experts_impl",
        lambda **kwargs: pytest.fail("Native experts must not call FL MoE"),
    )
    quant_config = _quant_config()
    arguments = _apply_arguments()

    moe_experts.VllmFunctionalW8A8Experts.apply(
        SimpleNamespace(quant_config=quant_config, _use_modular=False),
        **arguments,
    )

    assert calls[0]["hidden_states"].dtype == torch.bfloat16
    assert calls[0]["quant_config"] is quant_config
    assert calls[0]["activation"] is MoEActivation.SILU
    assert "inplace" not in calls[0]
    assert torch.equal(
        arguments["output"],
        torch.full_like(arguments["output"], 2),
    )


def test_functional_experts_call_fl_with_exact_w8a8_contract(monkeypatch):
    calls = []

    def fake_fused_experts_impl(**kwargs):
        calls.append(kwargs)
        return torch.full_like(kwargs["hidden_states"], 3)

    monkeypatch.setattr(
        fused_moe,
        "fused_experts_impl",
        fake_fused_experts_impl,
    )
    quant_config = _quant_config()
    instance = SimpleNamespace(quant_config=quant_config)
    arguments = _apply_arguments()

    moe_experts.FlagGemsW8A8Experts.apply(instance, **arguments)

    assert calls[0]["hidden_states"].dtype == torch.bfloat16
    assert calls[0]["hidden_states"].shape == (2, 4)
    assert calls[0]["w1"].shape == (2, 8, 4)
    assert calls[0]["w2"].shape == (2, 4, 4)
    assert calls[0]["w1_scale"] is quant_config.w1_scale
    assert calls[0]["w2_scale"] is quant_config.w2_scale
    assert calls[0]["w1_scale"].shape == (2, 8, 1)
    assert calls[0]["w2_scale"].shape == (2, 4, 1)
    assert calls[0]["a1_scale"] is None
    assert calls[0]["a2_scale"] is None
    assert calls[0]["use_int8_w8a8"] is True
    assert calls[0]["per_channel_quant"] is True
    assert calls[0]["activation"] == MoEActivation.SILU.value
    assert calls[0]["inplace"] is False
    assert torch.equal(
        arguments["output"],
        torch.full_like(arguments["output"], 3),
    )


def test_w8a8_reference_projections_with_remote_routes(monkeypatch):
    # Run the dispatched projections on CPU without requiring a Triton device.
    def quantize(A, **kwargs):
        assert kwargs["quant_dtype"] == torch.int8
        assert kwargs["per_act_token_quant"]
        return dynamic_per_token_quant_int8(A)

    monkeypatch.setattr(fused_moe, "tl", torch)
    monkeypatch.setattr(fused_moe, "moe_kernel_quantize_input", quantize)
    monkeypatch.setattr(
        fused_moe, "try_get_optimal_moe_config", lambda *a, **kw: {"BLOCK_SIZE_M": 2}
    )
    args = _apply_arguments()
    args.update(
        topk_ids=torch.tensor([[0, 2], [2, 1]], dtype=torch.int32),
        topk_weights=torch.tensor([[0.25, 0.75], [0.5, 0.5]]),
        global_num_experts=3,
        expert_map=torch.tensor([0, 1, -1], dtype=torch.int32),
    )
    config = _quant_config()
    config.w1_scale.fill_(0.25)
    config.w2_scale.fill_(0.25)
    config.w2_scale[1, ::2] *= 2
    ops = (
        "moe_align_block_size",
        "invoke_fused_moe_triton_kernel",
        "silu_and_mul",
        "moe_sum",
    )
    policy = SelectionPolicy.from_dict(
        strict=True, per_op_order={op: ["reference"] for op in ops}
    )
    instance = SimpleNamespace(quant_config=config)
    with policy_context(policy):
        moe_experts.FlagGemsW8A8Experts.apply(instance, **args)

    expected = torch.nn.functional.silu(args["hidden_states"])
    expected[0] *= 0.25
    expected[1, 1::2] *= 0.5
    torch.testing.assert_close(args["output"], expected, rtol=0.02, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "projection,alignment",
    [("flagos", "flagos"), ("flagos", "reference"), ("reference", "reference")],
)
def test_w8a8_experts_apply_channel_scales(projection, alignment):
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    order = {
        "moe_align_block_size": [alignment],
        "invoke_fused_moe_triton_kernel": [projection],
        "silu_and_mul": [projection],
        "moe_sum": [projection],
    }
    for op in ("moe_align_block_size", "invoke_fused_moe_triton_kernel", "moe_sum"):
        if "flagos" in order[op] and get_flaggems_operator(op) is None:
            pytest.skip(f"requires FlagGems {op}")

    # Reproduce the scale regression on the original TP2 expert shard.
    tokens, experts, hidden, intermediate, top_k = 128, 256, 2048, 256, 8
    if projection == "reference":
        tokens, experts, hidden, intermediate, top_k = 4, 4, 64, 32, 2
    x = torch.ones((tokens, hidden), device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(tokens * top_k, device=x.device, dtype=torch.int32)
    args = _apply_arguments()
    args.update(
        hidden_states=x,
        output=torch.empty_like(x),
        w1=torch.ones(
            (experts, 2 * intermediate, hidden), device=x.device, dtype=torch.int8
        ),
        w2=torch.ones(
            (experts, hidden, intermediate), device=x.device, dtype=torch.int8
        ),
        topk_weights=torch.full((tokens, top_k), 1 / top_k, device=x.device),
        topk_ids=(ids % experts).view(tokens, top_k),
        global_num_experts=experts,
    )
    config = _quant_config()
    config.w1_scale = torch.full(
        (experts, 2 * intermediate, 1), 1 / hidden, device=x.device
    )
    config.w2_scale = torch.full(
        (experts, hidden, 1), 1 / intermediate, device=x.device
    )
    instance = SimpleNamespace(quant_config=config)
    with policy_context(SelectionPolicy.from_dict(strict=True, per_op_order=order)):
        moe_experts.FlagGemsW8A8Experts.apply(instance, **args)
    # Unit projections and normalized router weights give SiLU(1) per channel.
    torch.testing.assert_close(
        args["output"], torch.nn.functional.silu(x), rtol=0.02, atol=0
    )


def test_functional_experts_rejects_prequantized_input(monkeypatch):
    monkeypatch.setattr(
        fused_moe,
        "fused_experts_impl",
        lambda **kwargs: pytest.fail("FL fused_experts must not run"),
    )
    instance = SimpleNamespace(
        quant_config=_quant_config(),
    )
    arguments = _apply_arguments()
    arguments["hidden_states"] = torch.ones((2, 4), dtype=torch.int8)
    arguments["a1q_scale"] = torch.ones((2, 1), dtype=torch.float32)

    with pytest.raises(ValueError, match="quantized before"):
        moe_experts.FlagGemsW8A8Experts.apply(instance, **arguments)


def test_functional_experts_rejects_activation_not_supported_by_flaggems(
    monkeypatch,
):
    monkeypatch.setattr(
        fused_moe,
        "fused_experts_impl",
        lambda **kwargs: pytest.fail("FL fused_experts must not run"),
    )
    arguments = _apply_arguments()
    arguments["activation"] = MoEActivation.GELU

    with pytest.raises(NotImplementedError, match="only silu"):
        moe_experts.FlagGemsW8A8Experts.apply(
            SimpleNamespace(quant_config=_quant_config()),
            **arguments,
        )


@pytest.mark.parametrize(
    ("scale_name", "bad_scale"),
    [
        ("w1_scale", torch.ones((2, 1, 8), dtype=torch.float32)),
        ("w2_scale", torch.ones((2, 1, 4), dtype=torch.float32)),
        ("w1_scale", torch.ones((2, 8, 1), dtype=torch.bfloat16)),
    ],
)
def test_functional_experts_rejects_incompatible_weight_scale(
    monkeypatch,
    scale_name,
    bad_scale,
):
    monkeypatch.setattr(
        fused_moe,
        "fused_experts_impl",
        lambda **kwargs: pytest.fail("FL fused_experts must not run"),
    )
    quant_config = _quant_config()
    setattr(quant_config, scale_name, bad_scale)
    instance = SimpleNamespace(quant_config=quant_config)

    with pytest.raises((TypeError, ValueError), match="weight scales|scale must"):
        moe_experts.FlagGemsW8A8Experts.apply(instance, **_apply_arguments())


@pytest.mark.parametrize(
    "activation,parameters",
    [
        (MoEActivation.GELU, {}),
        (MoEActivation.SILU, {"swiglu_limit": 7.0}),
        (MoEActivation.SILU, {"swiglu_alpha": 1.702, "swiglu_beta": 1.0}),
    ],
)
def test_native_experts_delegate_configurable_activation(
    monkeypatch, activation, parameters
):
    calls = []

    def init(self, moe_config, quant_config):
        self.quant_config = quant_config

    monkeypatch.setattr(moe_experts.TritonExperts, "__init__", init)
    monkeypatch.setattr(
        moe_experts.TritonExperts,
        "apply",
        lambda self, **kwargs: calls.append(kwargs),
    )
    monkeypatch.setattr(
        moe_experts,
        "_vllm_fused_experts",
        lambda **kwargs: pytest.fail(
            "Configurable activation must use modular experts"
        ),
    )
    from vllm.model_executor.layers.fused_moe.config import int8_w8a8_moe_quant_config

    quant_config = int8_w8a8_moe_quant_config(
        w1_scale=torch.ones((2, 8, 1)),
        w2_scale=torch.ones((2, 4, 1)),
        a1_scale=None,
        a2_scale=None,
        per_act_token_quant=True,
    )
    instance = moe_experts.VllmFunctionalW8A8Experts(
        SimpleNamespace(**parameters),
        quant_config,
    )
    arguments = _apply_arguments()
    arguments["activation"] = activation
    instance.apply(**arguments)
    assert len(calls) == 1
    assert calls[0].keys() == arguments.keys()
    assert all(calls[0][name] is value for name, value in arguments.items())
