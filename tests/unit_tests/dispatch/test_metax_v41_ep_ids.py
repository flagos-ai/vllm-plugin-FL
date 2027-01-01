# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native EP extra-token transport must match hidden/logit row order."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.metax.patches.deepseek_v41 import (
    ep_router_ids as patch,
)


@pytest.mark.parametrize("eligible", [True, False])
def test_sp_ht_eligibility_is_read_inside_the_moe_sizes_scope(monkeypatch, eligible):
    from vllm_fl.models.deepseek_v41 import residual_sp

    state = dict(in_scope=False, calls=[])

    @contextmanager
    def sizes_scope():
        state["in_scope"] = True
        try:
            yield
        finally:
            state["in_scope"] = False

    def ht_eligible(runner):
        assert state["in_scope"], "DP local_sizes is unset before MoERunner scope"
        state["calls"].append("eligible")
        return eligible

    expected = torch.arange(8).view(2, 4).float()
    shard = SimpleNamespace(gather=lambda x: x, partition=lambda x: x)
    monkeypatch.setattr(residual_sp, "active_token_shard", lambda: shard)
    monkeypatch.setattr(
        patch,
        "deepep_ht",
        SimpleNamespace(eligible=ht_eligible, forward=lambda *args: expected),
    )
    monkeypatch.setattr(
        patch, "_eager_ep_fence", lambda: state["calls"].append("fence")
    )
    runner = SimpleNamespace(
        _quant_method=type("MetaXCompressedTensorsW4A8Method", (), {})(),
        do_naive_dispatch_combine=True,
        router=SimpleNamespace(
            bias_vl=torch.ones(4), image_sentinel_lo=patch.IMAGE_SENTINEL_BASE_ID
        ),
        moe_config=SimpleNamespace(pcp_size=1, is_sequence_parallel=False),
        _fse_fuse_gate=False,
        routed_experts=SimpleNamespace(_ensure_moe_quant_config_init=lambda: None),
        _shared_experts=None,
        gate=lambda x: (x, None),
        _sequence_parallel_context=sizes_scope,
    )
    call = patch._wrap_forward_impl(lambda *args: pytest.fail("wrong fallback"))
    if eligible:
        assert (
            call(runner, expected, expected, None, torch.zeros(2, dtype=torch.int64))
            is expected
        )
    else:
        with pytest.raises(NotImplementedError, match="common eager HT"):
            call(runner, expected, expected, None, torch.zeros(2, dtype=torch.int64))
    assert state["calls"] == ["eligible", "fence"]
    assert not state["in_scope"]


def test_sp_gate_preserves_full_m_and_reuses_shared_input(monkeypatch):
    from vllm_fl.models.deepseek_v41 import residual_sp

    full = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    local = full[2:]
    weight = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]])
    gathers = []

    def gather(value):
        assert value is local
        gathers.append(value)
        return full

    shard = SimpleNamespace(gather=gather, partition=lambda x: x[2:])
    monkeypatch.setattr(residual_sp, "active_token_shard", lambda: shard)

    def gate(value):
        assert value is full
        return value @ weight.t(), None

    def ht(runner, hidden, logits, shared, ids, overlap, **kwargs):
        assert hidden is local and shared is full
        assert kwargs == {"shared_input_is_full": True} and not overlap
        torch.testing.assert_close(logits, (full @ weight.t())[2:])
        return hidden

    monkeypatch.setattr(
        patch, "deepep_ht", SimpleNamespace(eligible=lambda r: True, forward=ht)
    )
    monkeypatch.setattr(patch, "_eager_ep_fence", lambda: None)
    runner = SimpleNamespace(
        _quant_method=type("MetaXCompressedTensorsW4A8Method", (), {})(),
        do_naive_dispatch_combine=True,
        router=SimpleNamespace(
            bias_vl=torch.ones(2), image_sentinel_lo=patch.IMAGE_SENTINEL_BASE_ID
        ),
        moe_config=SimpleNamespace(pcp_size=1, is_sequence_parallel=False),
        _fse_fuse_gate=False,
        routed_experts=SimpleNamespace(_ensure_moe_quant_config_init=lambda: None),
        _shared_experts=SimpleNamespace(
            _layer=SimpleNamespace(),
            maybe_forward_async=lambda x: pytest.fail("SP shared must use full input"),
        ),
        gate=gate,
        _sequence_parallel_context=nullcontext,
    )
    call = patch._wrap_forward_impl(lambda *args: pytest.fail("wrong fallback"))
    assert call(runner, local, local, local, torch.zeros(2, dtype=torch.int32)) is local
    assert len(gathers) == 1


@pytest.mark.parametrize("mode", [patch.CUDAGraphMode.NONE, patch.CUDAGraphMode.FULL])
def test_image_ids_follow_dispatched_rows(monkeypatch, mode):
    calls = []
    local_ids = torch.tensor([129264, 42])
    other_ids = torch.tensor([17, 129264, 99])
    hidden = torch.arange(6).view(2, 3).float()
    other = torch.arange(9).view(3, 3).float() + 20

    def dispatch(x, logits, sequence_parallel, extra_tensors):
        calls.append("dispatch")
        torch.testing.assert_close(extra_tensors[0], local_ids)
        return (
            torch.cat([x, other]),
            torch.cat([logits, other * 2]),
            [torch.cat([local_ids, other_ids])],
        )

    monkeypatch.setattr(
        patch,
        "get_ep_group",
        lambda: SimpleNamespace(
            dispatch_router_logits=dispatch, barrier=lambda: calls.append("fence")
        ),
    )
    monkeypatch.setattr(
        patch,
        "get_forward_context",
        lambda: SimpleNamespace(cudagraph_runtime_mode=mode, dp_metadata=None),
    )
    method = type("MetaXCompressedTensorsW4A8Method", (), {})()

    def quant(**kwargs):
        calls.append("quant")
        torch.testing.assert_close(
            kwargs["input_ids"], torch.tensor([129264, 42, 17, 129264, 99])
        )
        assert kwargs["hidden_states"].shape[0] == kwargs["input_ids"].numel()
        assert (kwargs["input_ids"] == 129264).nonzero().flatten().tolist() == [0, 3]
        return None, kwargs["hidden_states"]

    runner = SimpleNamespace(
        _quant_method=method,
        do_naive_dispatch_combine=True,
        router=SimpleNamespace(
            bias_vl=torch.ones(4), image_sentinel_lo=129264, global_num_experts=384
        ),
        moe_config=SimpleNamespace(pcp_size=1, is_sequence_parallel=False),
        _fse_fuse_gate=False,
        routed_experts=SimpleNamespace(
            _ensure_moe_quant_config_init=lambda: calls.append("config")
        ),
        _shared_experts=None,
        gate=lambda x: (x * 2, None),
        _sequence_parallel_context=nullcontext,
        _apply_quant_method=quant,
        _maybe_combine=lambda shared, x: x,
    )
    wrapped = patch._wrap_forward_impl(lambda *args: pytest.fail("wrong fallback"))
    output = wrapped(runner, hidden, hidden, None, local_ids)
    torch.testing.assert_close(output, torch.cat([hidden, other]))
    expected = ["config", "dispatch", "quant"]
    if mode == patch.CUDAGraphMode.NONE:
        expected = ["config", "fence", "dispatch", "quant", "fence"]
    assert calls == expected
    runner.router.image_sentinel_lo = 0
    assert (
        patch._wrap_forward_impl(lambda *args: "original")(
            runner, hidden, hidden, None, local_ids
        )
        == "original"
    )


def test_unsupported_scope_fails_before_collective(monkeypatch):
    runner = SimpleNamespace(
        _quant_method=type("MetaXCompressedTensorsW4A8Method", (), {})(),
        do_naive_dispatch_combine=True,
        router=SimpleNamespace(bias_vl=torch.ones(4), image_sentinel_lo=129264),
        moe_config=SimpleNamespace(pcp_size=2, is_sequence_parallel=False),
        _fse_fuse_gate=False,
    )
    wrapped = patch._wrap_forward_impl(lambda *args: None)
    with pytest.raises(NotImplementedError, match="PCP1"):
        wrapped(
            runner,
            torch.zeros(1, 3),
            torch.zeros(1, 4),
            None,
            torch.zeros(1, dtype=torch.int64),
        )


@pytest.mark.parametrize("mode", [patch.CUDAGraphMode.NONE, patch.CUDAGraphMode.FULL])
def test_draft_preparation_fences_preserve_native_id_free_dispatch(monkeypatch, mode):
    calls = []
    monkeypatch.setattr(
        patch,
        "get_forward_context",
        lambda: SimpleNamespace(cudagraph_runtime_mode=mode, dp_metadata=None),
    )
    monkeypatch.setattr(
        patch,
        "get_ep_group",
        lambda: SimpleNamespace(barrier=lambda: calls.append("fence")),
    )

    def dispatch(x, logits):
        calls.append("dispatch")
        return x, logits

    def compute(**kwargs):
        calls.append("quant")
        assert kwargs["input_ids"] is None
        return None, kwargs["hidden_states"]

    runner = SimpleNamespace(
        _quant_method=type("MetaXCompressedTensorsW4A8Method", (), {})(),
        do_naive_dispatch_combine=True,
        router=SimpleNamespace(
            bias_vl=torch.ones(128), image_sentinel_lo=0, global_num_experts=128
        ),
        moe_config=SimpleNamespace(
            hidden_dim=5120, pcp_size=1, is_sequence_parallel=False
        ),
        _fse_fuse_gate=False,
        routed_experts=SimpleNamespace(_ensure_moe_quant_config_init=lambda: None),
        _shared_experts=None,
        gate=None,
        _sequence_parallel_context=nullcontext,
        _maybe_dispatch=dispatch,
        _apply_quant_method=compute,
        _maybe_combine=lambda shared, x: x,
    )
    x = torch.randn(2, 3)
    output = patch._wrap_forward_impl(lambda *args: pytest.fail("wrong fallback"))(
        runner, x, x, None
    )
    torch.testing.assert_close(output, x)
    assert calls == (
        ["fence", "dispatch", "quant", "fence"]
        if mode == patch.CUDAGraphMode.NONE
        else ["dispatch", "quant"]
    )


@pytest.mark.parametrize(
    "sizes,expected",
    [
        ([48] * 8, False),
        ([3071, 24, 24, 24, 24, 24, 24, 24], False),
        ([3072, 24, 24, 24, 24, 24, 24, 24], True),
        ([4053] * 8, True),
    ],
)
def test_sender_quantization_uses_shared_sizes(monkeypatch, sizes, expected):
    monkeypatch.setattr(patch, "USE_C550_DP8_1K_TUNING", True)
    monkeypatch.setattr(
        patch,
        "get_forward_context",
        lambda: SimpleNamespace(
            dp_metadata=SimpleNamespace(get_chunk_sizes_across_dp_rank=lambda: sizes)
        ),
    )
    assert patch._use_sender_quantization(True) == expected
    assert patch._use_sender_quantization(False) is False


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_mirror_dispatch_does_not_retry_after_a_failure(monkeypatch, mode):
    from vllm_fl.models.deepseek_v41 import node_experts, residual_sp

    calls = []

    def fail(*a, **kw):
        calls.append(mode)
        raise RuntimeError("local execution failed")

    def forbidden(*a, **kw):
        pytest.fail("an in-flight collective may not be retried")

    runner = SimpleNamespace(
        _quant_method=type("MetaXCompressedTensorsW4A8Method", (), {})(),
        do_naive_dispatch_combine=True,
        router=SimpleNamespace(
            bias_vl=torch.ones(2), image_sentinel_lo=patch.IMAGE_SENTINEL_BASE_ID
        ),
        moe_config=SimpleNamespace(pcp_size=1, is_sequence_parallel=False),
        _fse_fuse_gate=False,
        routed_experts=SimpleNamespace(
            _ensure_moe_quant_config_init=lambda: None, node_experts=object()
        ),
        _shared_experts=None,
        gate=None,
        _sequence_parallel_context=nullcontext,
    )
    monkeypatch.setattr(residual_sp, "active_token_shard", lambda: None)
    monkeypatch.setattr(
        patch,
        "deepep_ht",
        SimpleNamespace(
            eligible=lambda runner: True, forward=forbidden, _scope=object()
        ),
    )
    monkeypatch.setattr(patch, "_eager_ep_fence", forbidden)
    monkeypatch.setattr(
        node_experts, "forward", fail if mode == "prefill" else forbidden
    )
    monkeypatch.setattr(node_experts, "decode", fail if mode == "decode" else forbidden)
    ctx = node_experts.local_decode_capture() if mode == "decode" else nullcontext()
    with ctx, pytest.raises(RuntimeError, match="local execution failed"):
        patch._wrap_forward_impl(forbidden)(
            runner,
            torch.zeros(56, 4),
            torch.zeros(56, 384),
            None,
            torch.zeros(56, dtype=torch.int32),
        )
    assert calls == [mode]
