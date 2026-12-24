# Copyright (c) 2025 BAAI. All rights reserved.

"""Tests for worker output handling on non-generate runners."""

from types import SimpleNamespace


class _PoolingOutput:
    """Stand-in for a pooling/embedding runner output."""


def _worker_with_output(worker_module, output):
    worker = object.__new__(worker_module.WorkerFL)
    worker.model_runner = SimpleNamespace(
        execute_model=lambda scheduler_output, intermediate_tensors: output
    )
    worker.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            pass_config=SimpleNamespace(enable_sp=False)
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
    )
    worker.profiler = None
    return worker


def _scheduler_output():
    return SimpleNamespace(
        total_num_scheduled_tokens=1,
        num_scheduled_tokens={"req": 1},
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
    )


def test_execute_model_returns_pooling_output(monkeypatch):
    import vllm_fl.worker.worker as worker_module

    group = SimpleNamespace(is_first_rank=True, is_last_rank=True, rank_in_group=0)
    monkeypatch.setattr(worker_module, "get_pp_group", lambda: group)
    monkeypatch.setattr(worker_module, "get_tp_group", lambda: group)

    expected = _PoolingOutput()
    worker = _worker_with_output(worker_module, expected)

    assert worker.execute_model(_scheduler_output()) is expected


def test_execute_model_sends_pipeline_intermediate_tensors(monkeypatch):
    """The pooling fast return must not swallow inter-stage transfers."""
    from unittest.mock import Mock

    import torch

    import vllm_fl.worker.worker as worker_module

    send = Mock()
    pp = SimpleNamespace(
        is_first_rank=True, is_last_rank=False, rank_in_group=0, send_tensor_dict=send
    )
    tp = SimpleNamespace(rank_in_group=0)
    monkeypatch.setattr(worker_module, "get_pp_group", lambda: pp)
    monkeypatch.setattr(worker_module, "get_tp_group", lambda: tp)
    tensors = {"hidden_states": torch.zeros((1, 4))}
    output = worker_module.IntermediateTensors(tensors)
    worker = _worker_with_output(worker_module, output)
    worker.vllm_config.parallel_config = SimpleNamespace(
        pipeline_parallel_size=2, distributed_executor_backend="mp"
    )

    assert worker.execute_model(_scheduler_output()) is None
    send.assert_called_once_with(tensors, all_gather_group=tp, all_gather_tensors={})
