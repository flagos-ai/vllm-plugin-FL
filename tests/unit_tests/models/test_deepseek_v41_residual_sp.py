# SPDX-License-Identifier: Apache-2.0
"""Canonical mixed-batch ownership, zero padding and scoped reduction contracts."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
MODELS = ROOT / "vllm_fl/models/deepseek_v41"


@pytest.fixture
def sp(monkeypatch):
    def module(name, **attributes):
        value = ModuleType(name)
        value.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, value)

    def unavailable_local_sizes():
        raise AssertionError("MoE local_sizes is not ready at model entry")

    context = SimpleNamespace(
        cudagraph_runtime_mode=0,
        attn_metadata={},
        dp_metadata=SimpleNamespace(
            num_tokens_across_dp_cpu=torch.tensor([8192, 64]),
            get_chunk_sizes_across_dp_rank=unavailable_local_sizes,
        ),
    )
    group = SimpleNamespace(world_size=8, rank_in_group=0)
    module("vllm.config.compilation", CUDAGraphMode=SimpleNamespace(NONE=0))
    module("vllm.distributed", get_tp_group=lambda: group)
    module("vllm.forward_context", get_forward_context=lambda: context)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    spec = importlib.util.spec_from_file_location(
        "_residual_sp_test", MODELS / "residual_sp.py"
    )
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper, context


@pytest.mark.parametrize("rows", [0, 1, 7, 8, 9, 3073, 8191, 8192])
def test_partition_and_collectives_preserve_real_rows_and_zero_tail(sp, rows):
    helper, _ = sp
    value = torch.arange(rows * 3, dtype=torch.float32).reshape(rows, 3)
    cap = (rows + 7) // 8
    padded = torch.zeros(cap * 8, 3)
    padded[:rows] = value
    # Each rank contributes a different full-batch partial. Independently
    # construct their sum; real token identity must survive owned-row output.
    partials = [value * (rank + 1) for rank in range(8)]
    reduced = sum(partials)
    reduced_pad = torch.zeros_like(padded)
    reduced_pad[:rows] = reduced
    for rank in range(8):

        class Group:
            world_size = 8
            rank_in_group = rank

            def all_gather(self, local, dim):
                assert dim == 0
                torch.testing.assert_close(
                    local,
                    padded[self.rank_in_group * cap : (self.rank_in_group + 1) * cap],
                )
                return padded

            def all_reduce(self, local_partial):
                torch.testing.assert_close(local_partial, partials[self.rank_in_group])
                return reduced

        shard = helper.TokenShard(rows, Group())
        local = shard.partition(value)
        torch.testing.assert_close(shard.gather(local), value)
        torch.testing.assert_close(
            shard.sum_scatter(partials[rank]),
            reduced_pad[rank * cap : (rank + 1) * cap],
        )
        assert shard.valid_rows == max(0, min(cap, rows - rank * cap))


def test_nested_scope_and_failure_do_not_leak_token_ownership(sp):
    helper, _ = sp
    a = helper.TokenShard(8192, SimpleNamespace(world_size=8, rank_in_group=0))
    b = helper.TokenShard(8191, SimpleNamespace(world_size=8, rank_in_group=7))
    with a.activate():
        assert helper.active_token_shard() is a
        with pytest.raises(RuntimeError), b.activate():
            assert helper.active_token_shard() is b
            raise RuntimeError("scope exit")
        assert helper.active_token_shard() is a
    assert helper.active_token_shard() is None


def test_decode_graph_and_allocator_warmup_keep_the_stock_path(sp):
    helper, context = sp
    assert helper.maybe_token_shard(False, 8192) is None
    assert helper.maybe_token_shard(True, 64) is None
    assert helper.maybe_token_shard(True, 3072) is None
    assert helper.maybe_token_shard(True, 4096) is None
    assert helper.maybe_token_shard(True, 8191) is None
    assert helper.maybe_token_shard(True, 8192).capacity == 1024
    context.cudagraph_runtime_mode = 1
    assert helper.maybe_token_shard(True, 8192) is None
    context.cudagraph_runtime_mode = 0
    context.attn_metadata = None
    assert helper.maybe_token_shard(True, 8192) is None


def test_model_entry_uses_cpu_global_sizes_outside_the_moe_scope(sp):
    helper, context = sp
    assert helper.maybe_token_shard(True, 8192).rows == 8192
    context.dp_metadata.num_tokens_across_dp_cpu = torch.tensor([2048, 64])
    assert helper.maybe_token_shard(True, 3072) is None


def test_partial_linear_keeps_bias_and_parallel_input_contract(sp):
    helper, _ = sp
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    layer = SimpleNamespace(
        input_is_parallel=True,
        bias=None,
        quant_method=SimpleNamespace(apply=lambda owner, value, bias: value * 2),
    )
    torch.testing.assert_close(helper.row_parallel_partial(layer, x), x * 2)
    layer.bias = torch.ones(3)
    with pytest.raises(NotImplementedError):
        helper.row_parallel_partial(layer, x)


def test_residual_sp_configuration_requires_cp_and_pp1():
    spec = importlib.util.spec_from_file_location(
        "_residual_sp_config", MODELS / "config.py"
    )
    cfg_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg_module)
    cfg = SimpleNamespace(
        additional_config={},
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8, data_parallel_size=2, pipeline_parallel_size=1
        ),
    )
    assert not cfg_module.residual_sequence_parallel(cfg)
    cfg.additional_config = {cfg_module.RESIDUAL_SEQUENCE_PARALLEL: True}
    with pytest.raises(ValueError, match="requires"):
        cfg_module.residual_sequence_parallel(cfg)
    cfg.additional_config.update(
        {cfg_module.PREFILL_QUERY_PARALLEL: True, cfg_module.SMALL_HEAD_ATTENTION: True}
    )
    assert cfg_module.residual_sequence_parallel(cfg)
    cfg.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="PP1"):
        cfg_module.residual_sequence_parallel(cfg)
