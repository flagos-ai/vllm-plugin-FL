# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Forward-local reduction state and TP token ownership, without GPU work."""

import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
FILE = ROOT / "vllm_fl/dispatch/backends/vendor/metax/patches/deepseek_v41/deepep_ht.py"


@pytest.fixture
def helper(monkeypatch):
    def module(name, **attrs):
        m = ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)

    modes = SimpleNamespace(NONE=0, FULL=1)
    ctx = SimpleNamespace(
        cudagraph_runtime_mode=0,
        dp_metadata=SimpleNamespace(
            get_chunk_sizes_across_dp_rank=lambda: [4096, 0, 16, 16, 16, 16, 16, 16]
        ),
    )
    module("vllm.config.compilation", CUDAGraphMode=modes)
    module("vllm.distributed", get_ep_group=lambda: None, get_tp_group=lambda: None)
    module("vllm.forward_context", get_forward_context=lambda: ctx)
    module("vllm.logger", init_logger=logging.getLogger)
    module(
        "vllm_fl.models.deepseek_v41.residual_sp",
        active_token_shard=lambda: None,
    )
    module(
        "vllm.model_executor.layers.fused_moe.runner.shared_experts",
        SharedExpertsOrder=SimpleNamespace(NO_OVERLAP=0),
    )

    def quantize(value, scale, azp, symmetric):
        assert scale is None and azp is None and symmetric
        return value, torch.ones(len(value), 1), None

    module(
        "vllm_fl.dispatch",
        resolve_op=lambda name: quantize if name == "scaled_int8_quant" else None,
    )
    monkeypatch.setenv("VLLM_FL_METAX_V41_DEEPEP_HT", "1")
    spec = importlib.util.spec_from_file_location("_test_deepep_ht", FILE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, ctx


@pytest.mark.parametrize("rows", [0, 1, 3, 16, 4095])
@pytest.mark.parametrize("size", [1, 2])
def test_tp_partition_exact_ownership(helper, rows, size):
    m, _ = helper
    parts = [m.partition(rows, size, rank) for rank in range(size)]
    assert [j for _, lo, hi in parts for j in range(lo, hi)] == list(range(rows))
    assert len({cap for cap, _, _ in parts}) == 1


def test_reduction_scope_is_forward_local(helper):
    m, _ = helper

    class Runner:
        def _maybe_reduce_shared_expert_output(self, value, reduced=None):
            return value

        @property
        def _fused_output_is_reduced(self):
            return False

        def forward(self, fail=False):
            assert not self._fused_output_is_reduced
            m._scope.get()[1] = True
            assert self._fused_output_is_reduced
            if fail:
                raise RuntimeError("expected")
            return 7

    class Group:
        def destroy(self):
            pass

    for cls, name, value in m.prepare(Runner, Group):
        setattr(cls, name, value)
    r = Runner()
    assert r.forward() == 7
    assert m._scope.get() is None and not r._fused_output_is_reduced
    with pytest.raises(RuntimeError, match="expected"):
        r.forward(True)
    assert m._scope.get() is None and not r._fused_output_is_reduced


def test_sp_shared_result_is_not_reduced_across_different_tokens(helper, monkeypatch):
    m, _ = helper

    class Runner:
        @property
        def _fused_output_is_reduced(self):
            return False

        def _maybe_reduce_shared_expert_output(self, value, reduced=None):
            return ("original-reduction", value)

        def forward(self, value):
            m._scope.get()[1] = True
            return self._maybe_reduce_shared_expert_output(value, True)

    class Group:
        def destroy(self):
            pass

    for cls, name, value in m.prepare(Runner, Group):
        setattr(cls, name, value)
    result = object()
    assert Runner().forward(result) == ("original-reduction", result)
    monkeypatch.setattr(m, "active_token_shard", lambda: object())
    assert Runner().forward(result) is result
    assert m._scope.get() is None


def test_only_common_eager_prefill_is_eligible(helper):
    m, ctx = helper
    r = SimpleNamespace(moe_config=SimpleNamespace(skip_final_all_reduce=False))
    assert not m.eligible(r)
    token = m._scope.set([r, False])
    try:
        assert m.eligible(r)
        ctx.cudagraph_runtime_mode = 1
        assert not m.eligible(r)
        ctx.cudagraph_runtime_mode = 0
        r.moe_config.skip_final_all_reduce = True
        assert not m.eligible(r)
        r.moe_config.skip_final_all_reduce = False
        ctx.dp_metadata.get_chunk_sizes_across_dp_rank = lambda: [128] * 8
        assert not m.eligible(r)
    finally:
        m._scope.reset(token)


def test_ht_consumes_existing_sp_shard_and_routes_no_tail_padding(helper, monkeypatch):
    m, _ = helper
    shard = SimpleNamespace(rows=8191, capacity=1024, valid_rows=1023)
    hidden = torch.arange(1024 * 4, dtype=torch.float32).reshape(1024, 4)
    hidden[-1].fill_(777)
    raw_ids = torch.arange(1024)
    calls = {}

    class Buffer:
        def get_dispatch_layout(self, ids, experts):
            calls["ids"] = ids.clone()
            return (None, None, None, None)

        def dispatch(self, local, **kwargs):
            values, scale = local
            assert scale.shape == (1024, 1)
            calls["local"] = values.clone()
            return local, kwargs["topk_idx"], kwargs["topk_weights"], [], object(), None

        def combine(self, output, handle, **kwargs):
            return output, None, None

    def router(**kwargs):
        assert kwargs["hidden_states"].shape[0] == 1023
        assert kwargs["input_ids"].tolist() == list(range(1023))
        return torch.ones(1023, 6), torch.zeros(1023, 6, dtype=torch.int64)

    def forbidden_gather(*args, **kwargs):
        raise AssertionError("HT must retain the existing token shard")

    runner = SimpleNamespace(
        router=SimpleNamespace(select_experts=router),
        routed_experts=SimpleNamespace(global_num_experts=256),
        _shared_experts=None,
        shared_experts=None,
        _maybe_apply_shared_experts=lambda *args: None,
        _quant_method=SimpleNamespace(apply=lambda **kwargs: kwargs["x"] * 2),
    )
    monkeypatch.setattr(m, "active_token_shard", lambda: shard)
    monkeypatch.setattr(
        m, "get_ep_group", lambda: SimpleNamespace(barrier=lambda: None)
    )
    monkeypatch.setattr(
        m,
        "get_tp_group",
        lambda: SimpleNamespace(
            world_size=8, rank_in_group=7, all_gather=forbidden_gather
        ),
    )
    monkeypatch.setattr(m, "_get_buffer", lambda *args: Buffer())
    monkeypatch.setattr(m.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(m.torch.cuda, "synchronize", lambda: None)
    token = m._scope.set([runner, False])
    try:
        actual = m.forward(runner, hidden, hidden, None, raw_ids, False)
        torch.testing.assert_close(actual[:1023], hidden[:1023] * 2)
        assert actual.shape == (1024, 4) and torch.count_nonzero(actual[-1]) == 0
        assert (calls["ids"][-1] == -1).all()
        assert torch.count_nonzero(calls["local"][-1]) == 0
        assert m._scope.get()[1]
    finally:
        m._scope.reset(token)


def test_ht_reuses_full_shared_input_without_another_gather(helper, monkeypatch):
    m, _ = helper
    full = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    hidden = full[2:]

    def forbidden(*args):
        raise AssertionError("full shared input must not be gathered twice")

    shard = SimpleNamespace(
        rows=4,
        capacity=2,
        valid_rows=2,
        gather=forbidden,
        sum_scatter=lambda value: value[2:] * 2,
    )
    shared = SimpleNamespace(
        _layer=SimpleNamespace(down_proj=SimpleNamespace(reduce_results=False)),
        output=None,
    )

    def compute_shared(value, order):
        assert value is full
        shared.output = value

    class Buffer:
        def get_dispatch_layout(self, *args):
            return (None, None, None, None)

        def dispatch(self, value, **kwargs):
            return value, kwargs["topk_idx"], kwargs["topk_weights"], [], object(), None

        def combine(self, value, *args, **kwargs):
            return value, None, None

    runner = SimpleNamespace(
        router=SimpleNamespace(
            select_experts=lambda **kw: (
                torch.ones(2, 1),
                torch.zeros(2, 1, dtype=torch.int64),
            )
        ),
        routed_experts=SimpleNamespace(global_num_experts=2),
        _shared_experts=shared,
        shared_experts=shared,
        _maybe_apply_shared_experts=compute_shared,
        _quant_method=SimpleNamespace(apply=lambda **kw: kw["x"] * 3),
    )
    monkeypatch.setattr(m, "active_token_shard", lambda: shard)
    monkeypatch.setattr(
        m, "get_ep_group", lambda: SimpleNamespace(barrier=lambda: None)
    )
    monkeypatch.setattr(
        m,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=2, rank_in_group=1, all_gather=forbidden),
    )
    monkeypatch.setattr(m, "_get_buffer", lambda *args: Buffer())
    monkeypatch.setattr(m.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(m.torch.cuda, "synchronize", lambda: None)
    token = m._scope.set([runner, False])
    try:
        shared_out, routed = m.forward(
            runner,
            hidden,
            hidden,
            full,
            torch.zeros(2, dtype=torch.int32),
            False,
            shared_input_is_full=True,
        )
        torch.testing.assert_close(shared_out, hidden * 2)
        torch.testing.assert_close(routed, hidden * 3)
    finally:
        m._scope.reset(token)


def test_invalid_full_shared_layout_fails_before_buffer_initialization(
    helper, monkeypatch
):
    m, _ = helper
    monkeypatch.setattr(m, "active_token_shard", lambda: None)
    monkeypatch.setattr(m, "get_ep_group", lambda: None)
    monkeypatch.setattr(
        m, "get_tp_group", lambda: SimpleNamespace(world_size=2, rank_in_group=0)
    )
    monkeypatch.setattr(
        m,
        "_get_buffer",
        lambda *args: pytest.fail("invalid layout must fail before collectives"),
    )
    value = torch.zeros(2, 4)
    with pytest.raises(ValueError, match="full shared input"):
        m.forward(None, value, value, value, None, False, shared_input_is_full=True)
