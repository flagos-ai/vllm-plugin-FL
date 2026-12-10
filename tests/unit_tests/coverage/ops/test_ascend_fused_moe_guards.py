# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU guards and routing contracts for the Ascend fused/grouped MoE seams.

Both modules import ``torch_npu`` at module scope. A recording stand-in keeps
the native routing/matmul seams observable while the guards, the unquantized
delegation and the grouped slow path run on CPU tensors.
"""

import builtins
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_IMPL = _REPO_ROOT / "vllm_fl/dispatch/backends/vendor/ascend/impl"
_INJECTED = set()


class _NpuOps(ModuleType):
    """Recording ``torch_npu`` stand-in with a real grouped matmul."""

    def __init__(self):
        super().__init__("torch_npu")
        self.routing_calls = []
        self.matmul_calls = []
        self.swiglu_calls = []
        self.unpermute_calls = []

    def npu_moe_init_routing_v2(self, x, ids, **kwargs):
        self.routing_calls.append((x, ids, kwargs))
        tokens, top_k = ids.shape
        routed = x.repeat_interleave(top_k, dim=0)
        row_indices = torch.arange(tokens * top_k).view_as(ids)
        valid = ids.flatten() >= 0
        counts = torch.bincount(
            ids.flatten()[valid], minlength=kwargs["expert_num"]
        ).to(torch.int32)
        return routed, row_indices, counts, None

    def npu_grouped_matmul(
        self,
        x,
        weight,
        bias=None,
        group_list=None,
        group_list_type=0,
        group_type=0,
        split_item=0,
    ):
        self.matmul_calls.append(
            SimpleNamespace(
                x=x[0],
                weight=weight[0],
                bias=bias,
                group_list=group_list,
                split_item=split_item,
            )
        )
        rows, matrix = x[0], weight[0]
        if group_list is None:
            return [rows @ matrix[0]]
        outputs = []
        start = 0
        for expert, count in enumerate(group_list.tolist()):
            if count:
                chunk = rows[start : start + count]
                addition = 0 if bias is None else bias[0][expert].to(chunk.dtype)
                outputs.append(chunk @ matrix[expert] + addition)
            start += count
        if start < rows.shape[0]:
            outputs.append(rows[start:])
        if not outputs:
            result = rows.new_zeros((0, matrix.shape[-1]))
        else:
            result = torch.cat(outputs, dim=0)
        return [result]

    def npu_swiglu(self, value, dim=-1):
        self.swiglu_calls.append((value, dim))
        return value

    def npu_moe_token_unpermute(self, permuted_tokens, sorted_indices, probs=None):
        self.unpermute_calls.append((permuted_tokens, sorted_indices, probs))
        tokens = probs.shape[0] if probs is not None else permuted_tokens.shape[0]
        return permuted_tokens[:tokens]


_NPU = _NpuOps()
_FUSED_DELEGATE = {"_torch_fused_experts_impl": None}
_FAKE_FUSED = ModuleType("fused_moe")
_FAKE_FUSED._torch_fused_experts_impl = lambda *args, **kwargs: "delegated"
_REAL_IMPORT = builtins.__import__


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name == "torch_npu":
        return _NPU
    if level == 1 and name == "fused_moe":
        return _FAKE_FUSED
    return _REAL_IMPORT(name, globals, locals, fromlist, level)


def _load(path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__dict__["__builtins__"] = {**vars(builtins), "__import__": _import}
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[module_name]
    return module


_LOADED = False


def _load_under_test():
    """Load the MoE sources once, at test time (never at collection)."""
    global _LOADED, fused_moe, grouped_moe
    if _LOADED:
        return
    fused_moe = _load(_IMPL / "fused_moe.py", "_ascend_fused_moe_under_test")
    grouped_moe = _load(_IMPL / "grouped_moe.py", "_ascend_grouped_moe_under_test")
    _LOADED = True


@pytest.fixture(autouse=True)
def _reset_recorders(monkeypatch):
    _load_under_test()
    monkeypatch.setattr(_NPU, "routing_calls", [])
    monkeypatch.setattr(_NPU, "matmul_calls", [])
    monkeypatch.setattr(_NPU, "swiglu_calls", [])
    monkeypatch.setattr(_NPU, "unpermute_calls", [])
    monkeypatch.setattr(_FAKE_FUSED, "_torch_fused_experts_impl", lambda *a, **k: a)
    yield
    for name in _INJECTED:
        sys.modules.pop(name, None)
    _INJECTED.clear()


def _unquantized_inputs(dtype=torch.float16, hidden=4):
    hidden_states = torch.randn(2, hidden, dtype=dtype)
    w1 = torch.randn(4, 4, hidden, dtype=dtype)
    w2 = torch.randn(4, hidden, 4, dtype=dtype)
    topk_weights = torch.rand(2, 2)
    topk_ids = torch.tensor([[0, 1], [2, 3]])
    return hidden_states, w1, w2, topk_weights, topk_ids


def _valid_fused_call(**overrides):
    hidden_states, w1, w2, topk_weights, topk_ids = _unquantized_inputs()
    arguments = {
        "hidden_states": hidden_states,
        "w1": w1,
        "w2": w2,
        "topk_weights": topk_weights,
        "topk_ids": topk_ids,
    }
    arguments.update(overrides)
    return arguments


@pytest.mark.parametrize(
    "flag",
    [
        "use_fp8_w8a8",
        "use_int8_w8a8",
        "use_int8_w8a16",
        "use_int4_w4a16",
        "per_channel_quant",
    ],
)
def test_fused_experts_impl_rejects_quantization_flags(flag):
    with pytest.raises(NotImplementedError, match="unquantized"):
        fused_moe.fused_experts_impl(**_valid_fused_call(**{flag: True}))


@pytest.mark.parametrize(
    "metadata",
    [
        "w1_scale",
        "w2_scale",
        "w1_zp",
        "w2_zp",
        "a1_scale",
        "a2_scale",
        "block_shape",
        "w1_bias",
        "w2_bias",
    ],
)
def test_fused_experts_impl_rejects_quantization_metadata(metadata):
    with pytest.raises(NotImplementedError, match="unquantized"):
        fused_moe.fused_experts_impl(**_valid_fused_call(**{metadata: torch.ones(1)}))


def test_fused_experts_impl_checks_hidden_size():
    arguments = _valid_fused_call()
    arguments["w1"] = torch.randn(4, 4, 8, dtype=torch.float16)

    with pytest.raises(AssertionError, match="Hidden size mismatch"):
        fused_moe.fused_experts_impl(**arguments)


def test_fused_experts_impl_checks_topk_shapes():
    arguments = _valid_fused_call()
    arguments["topk_weights"] = torch.rand(2, 3)

    with pytest.raises(AssertionError, match="topk shape mismatch"):
        fused_moe.fused_experts_impl(**arguments)


def test_fused_experts_impl_requires_contiguous_hidden_states():
    hidden_states, w1, w2, topk_weights, topk_ids = _unquantized_inputs()
    non_contiguous = hidden_states.t().contiguous().t()

    with pytest.raises(AssertionError, match="contiguous"):
        fused_moe.fused_experts_impl(non_contiguous, w1, w2, topk_weights, topk_ids)


def test_fused_experts_impl_requires_unit_last_stride():
    hidden_states, _, w2, topk_weights, topk_ids = _unquantized_inputs()
    strided = torch.randn(4, 4, 8, dtype=torch.float16)[:, :, ::2]

    with pytest.raises(AssertionError, match="Stride of last dimension"):
        fused_moe.fused_experts_impl(hidden_states, strided, w2, topk_weights, topk_ids)
    with pytest.raises(AssertionError, match="Stride of last dimension"):
        fused_moe.fused_experts_impl(
            hidden_states,
            torch.randn(4, 4, 4, dtype=torch.float16),
            torch.randn(4, 4, 8, dtype=torch.float16)[:, :, ::2],
            topk_weights,
            topk_ids,
        )


def test_fused_experts_impl_rejects_float32_hidden_states():
    arguments = _valid_fused_call()
    arguments["hidden_states"] = arguments["hidden_states"].float()

    with pytest.raises(AssertionError):
        fused_moe.fused_experts_impl(**arguments)


def test_fused_experts_impl_delegates_unquantized_arguments(monkeypatch):
    calls = []

    def recorder(**kwargs):
        calls.append(kwargs)
        return "fused-result"

    monkeypatch.setattr(fused_moe, "_torch_fused_experts_impl", recorder)
    arguments = _valid_fused_call(inplace=True, activation="gelu")

    result = fused_moe.fused_experts_impl(**arguments)

    assert result == "fused-result"
    assert calls[0]["hidden_states"] is arguments["hidden_states"]
    assert calls[0]["w1"] is arguments["w1"]
    assert calls[0]["w2"] is arguments["w2"]
    assert calls[0]["topk_weights"] is arguments["topk_weights"]
    assert calls[0]["topk_ids"] is arguments["topk_ids"]
    assert calls[0]["inplace"] is True
    assert calls[0]["activation"] == "gelu"
    assert calls[0]["global_num_experts"] == -1
    assert calls[0]["expert_map"] is None


def _routed_inputs(num_tokens=2, hidden=4, top_k=2):
    hidden_states = torch.randn(num_tokens, hidden, dtype=torch.float16)
    w1 = torch.randn(4, 4, hidden, dtype=torch.float16)
    w2 = torch.randn(4, 4, hidden, dtype=torch.float16)
    topk_weights = torch.rand(num_tokens, top_k)
    topk_ids = torch.arange(num_tokens * top_k).view(num_tokens, top_k) % 4
    return hidden_states, w1, w2, topk_weights, topk_ids


def test_torch_fused_experts_impl_rejects_remote_experts():
    arguments = _routed_inputs()

    with pytest.raises(NotImplementedError, match="all experts locally"):
        fused_moe._torch_fused_experts_impl(*arguments, expert_map=torch.arange(4))
    with pytest.raises(NotImplementedError, match="all experts locally"):
        fused_moe._torch_fused_experts_impl(*arguments, global_num_experts=8)


def test_torch_fused_experts_impl_rejects_input_router_weights():
    with pytest.raises(NotImplementedError, match="output router weights"):
        fused_moe._torch_fused_experts_impl(
            *_routed_inputs(), apply_router_weight_on_input=True
        )


def test_torch_fused_experts_impl_rejects_unknown_activation():
    with pytest.raises(NotImplementedError, match="Unsupported Ascend MoE"):
        fused_moe._torch_fused_experts_impl(*_routed_inputs(), activation="swish")


def test_torch_fused_experts_impl_early_returns_for_empty_tokens():
    hidden_states, w1, w2, topk_weights, topk_ids = _routed_inputs(num_tokens=0)

    result = fused_moe._torch_fused_experts_impl(
        hidden_states, w1, w2, topk_weights, topk_ids
    )
    inplace = fused_moe._torch_fused_experts_impl(
        hidden_states, w1, w2, topk_weights, topk_ids, inplace=True
    )

    assert result.shape == hidden_states.shape
    assert result is not hidden_states
    assert inplace is hidden_states
    assert _NPU.routing_calls == []


@pytest.mark.parametrize(
    ("activation", "expected"),
    [
        ("silu", "swiglu"),
        ("gelu", ("gelu", "none")),
        ("gelu_tanh", ("gelu", "tanh")),
        ("silu_no_mul", ("silu", None)),
        ("gelu_no_mul", ("gelu", None)),
    ],
)
def test_torch_fused_experts_impl_selects_activation(monkeypatch, activation, expected):
    hidden_states, w1, w2, topk_weights, topk_ids = _routed_inputs()
    if activation in ("gelu", "gelu_tanh"):
        w2 = torch.randn(4, 4, 2, dtype=torch.float16)
    functional_calls = []

    def gelu(value, approximate=None):
        functional_calls.append(("gelu", approximate))
        return value

    def silu(value):
        functional_calls.append(("silu", None))
        return value

    monkeypatch.setattr(fused_moe, "F", SimpleNamespace(gelu=gelu, silu=silu))

    result = fused_moe._torch_fused_experts_impl(
        hidden_states, w1, w2, topk_weights, topk_ids, activation=activation
    )

    assert result.shape == hidden_states.shape
    if expected == "swiglu":
        assert len(_NPU.swiglu_calls) == 1
    else:
        assert functional_calls[0] == expected


def test_torch_fused_experts_impl_inplace_copies_result():
    hidden_states, w1, w2, topk_weights, topk_ids = _routed_inputs()
    base = torch.full_like(hidden_states, 7)
    expected = fused_moe._torch_fused_experts_impl(
        base.clone(), w1, w2, topk_weights, topk_ids
    )
    target = base.clone()

    result = fused_moe._torch_fused_experts_impl(
        target, w1, w2, topk_weights, topk_ids, inplace=True
    )

    assert result is target
    torch.testing.assert_close(target, expected)


@pytest.mark.parametrize("renormalize", [False, True])
def test_topk_softmax_matches_softmax_reference(renormalize):
    gating = torch.tensor([[0.1, 0.9, -0.2, 0.4], [2.0, 1.0, -1.0, 0.5]])
    topk_weights = torch.zeros(2, 2)
    topk_ids = torch.zeros(2, 2, dtype=torch.int64)
    scratch = torch.zeros(2, 2)

    fused_moe.topk_softmax(topk_weights, topk_ids, scratch, gating, renormalize)

    scores = gating.float().softmax(dim=-1)
    expected_weights, expected_ids = scores.topk(2, dim=-1)
    if renormalize:
        expected_weights = expected_weights / expected_weights.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(topk_weights, expected_weights)
    torch.testing.assert_close(topk_ids, expected_ids)


def _grouped_inputs(*, w2_in=4, top_k=2, hidden=4):
    hidden_states = torch.randn(2, hidden, dtype=torch.float16)
    w1 = torch.randn(4, 4, hidden, dtype=torch.float16)
    w2 = torch.randn(4, 4, w2_in, dtype=torch.float16)
    topk_weights = torch.rand(2, top_k)
    topk_ids = torch.tensor([[0, 1], [2, 3]])
    return hidden_states, w1, w2, topk_weights, topk_ids


def _grouped_call(**overrides):
    hidden_states, w1, w2, topk_weights, topk_ids = _grouped_inputs()
    arguments = {
        "hidden_states": hidden_states,
        "w1": w1,
        "w2": w2,
        "topk_weights": topk_weights,
        "topk_ids": topk_ids,
        "activation": "silu",
        "expert_map": None,
        "apply_router_weight_on_input": False,
    }
    arguments.update(overrides)
    return arguments


def test_grouped_experts_rejects_unknown_activation():
    with pytest.raises(NotImplementedError, match="activation"):
        grouped_moe.grouped_experts(**_grouped_call(activation="swish"))


def test_grouped_experts_rejects_clamp_without_silu():
    with pytest.raises(NotImplementedError, match="clamp requires silu"):
        grouped_moe.grouped_experts(**_grouped_call(activation="gelu", clamp_limit=1.0))


def test_grouped_experts_returns_empty_shape_for_no_tokens():
    hidden_states, w1, w2, topk_weights, topk_ids = _grouped_inputs()
    result = grouped_moe.grouped_experts(
        hidden_states.new_empty((0, hidden_states.shape[1])),
        w1,
        w2,
        topk_weights.new_empty((0, 2)),
        topk_ids.new_empty((0, 2)),
        activation="silu",
        expert_map=None,
        apply_router_weight_on_input=False,
    )

    assert result.shape == (0, w2.shape[1])


def test_grouped_experts_fast_path_delegates_to_fused_impl(monkeypatch):
    recorded = []

    def delegate(*args, **kwargs):
        recorded.append((args, kwargs))
        return "fast-path"

    monkeypatch.setattr(_FAKE_FUSED, "_torch_fused_experts_impl", delegate)

    result = grouped_moe.grouped_experts(**_grouped_call())

    assert result == "fast-path"
    assert recorded[0][1]["activation"] == "silu"


def test_grouped_experts_slow_path_drops_unmapped_routes():
    arguments = _grouped_call(expert_map=torch.full((4,), -1, dtype=torch.int64))

    result = grouped_moe.grouped_experts(**arguments)

    assert result.shape == (2, arguments["w2"].shape[1])
    assert torch.count_nonzero(result) == 0
    assert _NPU.matmul_calls == []


def test_grouped_experts_slow_path_applies_bias_and_router_weights():
    arguments = _grouped_call(
        w1_bias=torch.randn(4, 4, dtype=torch.float16),
        apply_router_weight_on_input=False,
    )

    result = grouped_moe.grouped_experts(**arguments)

    assert result.shape == (2, arguments["w2"].shape[1])
    assert len(_NPU.matmul_calls) == 2
    assert _NPU.matmul_calls[0].bias is not None
    assert _NPU.matmul_calls[0].group_list.tolist() == [1, 1, 1, 1]


def test_grouped_experts_slow_path_clamps_silu_before_matmul():
    arguments = _grouped_call(
        activation="silu",
        clamp_limit=0.5,
        w2=_grouped_inputs(w2_in=2)[2],
    )

    result = grouped_moe.grouped_experts(**arguments)

    assert result.shape == (2, arguments["w2"].shape[1])
    assert _NPU.swiglu_calls == []
    assert len(_NPU.matmul_calls) == 2


def test_grouped_experts_slow_path_input_router_weights_skip_scaling():
    arguments = _grouped_call(apply_router_weight_on_input=True)

    result = grouped_moe.grouped_experts(**arguments)

    assert result.shape == (2, arguments["w2"].shape[1])
    assert len(_NPU.matmul_calls) == 2
