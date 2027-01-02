# Copyright (c) 2026 BAAI. All rights reserved.
"""Exercise the handoff from ModelRunnerFL._pool to WorkerFL.execute_model."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch


@pytest.fixture
def pooling_worker(monkeypatch):
    from vllm_fl.worker import worker

    group = Mock(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(worker, "get_pp_group", lambda: group)
    target = SimpleNamespace(
        model_runner=Mock(),
        annotate_profile=lambda _: nullcontext(),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=1),
            compilation_config=SimpleNamespace(),
        ),
    )
    schedule = SimpleNamespace(total_num_scheduled_tokens=3)

    def execute():
        return worker.WorkerFL.execute_model(target, schedule)

    yield target.model_runner, execute
    target.model_runner.execute_model.assert_called_once_with(schedule, None)
    group.send_tensor_dict.assert_not_called()


@pytest.mark.parametrize("mode", ["sync", "async", "unfinished", "copy_error"])
def test_pooling_output_lifetime(pooling_worker, monkeypatch, mode):
    from vllm_fl.worker import model_runner as module

    runner, execute = pooling_worker
    # Two chunks, only the first prompt is complete. Use real CPU tensors and
    # control stream completion explicitly so premature synchronization is visible.
    batch = runner.input_batch
    batch.num_reqs = 2
    batch.req_ids = ["a", "b"]
    batch.req_id_to_index = {"a": 0, "b": 1}
    batch.pooling_params = [None, None]
    metadata = batch.get_pooling_metadata.return_value
    metadata.prompt_lens = [3 if mode == "unfinished" else 2, 4]
    runner.optimistic_seq_lens_cpu = np.array([2, 1])
    runner.query_start_loc.gpu = torch.tensor([0, 2, 3])
    runner.model.pooler.return_value = torch.tensor([[0.75], [0.25]])
    postprocess = runner.late_interaction_runner.postprocess_pooler_output
    postprocess.side_effect = lambda raw_pooler_output, **kwargs: raw_pooler_output

    device = Mock()
    device.stream.return_value = nullcontext()
    platform = SimpleNamespace(
        is_cuda_alike=lambda: mode != "sync", torch_device_fn=device
    )
    event = Mock()
    monkeypatch.setattr(module, "current_platform", platform)
    monkeypatch.setattr(torch, "Event", lambda: event)
    output = module.ModelRunnerFL._pool(
        runner, torch.zeros(3, 2), 3, np.array([2, 1]), None
    )
    runner.execute_model.return_value = output
    result = execute()
    assert result is output
    event.synchronize.assert_not_called()

    if mode in ("async", "copy_error"):
        assert isinstance(result, module.AsyncGPUPoolingModelRunnerOutput)
        runner._sync_device.assert_not_called()
        stream = runner._get_or_create_async_output_copy_stream.return_value
        stream.wait_stream.assert_called_once_with(device.current_stream.return_value)
        event.record.assert_called_once_with()
        if mode == "copy_error":
            event.synchronize.side_effect = RuntimeError("pooling copy failed")
            with pytest.raises(RuntimeError, match="pooling copy failed"):
                result.get_output()
            event.synchronize.assert_called_once_with()
            return
        result = result.get_output()
        event.synchronize.assert_called_once_with()
    else:
        runner._get_or_create_async_output_copy_stream.assert_not_called()
        if mode == "sync":
            runner._sync_device.assert_called_once_with()
        else:
            runner._sync_device.assert_not_called()

    assert isinstance(result, module.ModelRunnerOutput)
    assert result.req_ids == ["a", "b"]
    assert result.req_id_to_index == {"a": 0, "b": 1}
    assert len(result.pooler_output) == 2
    assert result.pooler_output[1] is None
    if mode == "unfinished":
        assert result.pooler_output[0] is None
    else:
        torch.testing.assert_close(result.pooler_output[0], torch.tensor([0.75]))


def test_runner_error_is_not_retried(pooling_worker):
    runner, execute = pooling_worker
    runner.execute_model.side_effect = RuntimeError("pooling failed")
    with pytest.raises(RuntimeError, match="pooling failed"):
        execute()


def test_unexpected_runner_output_is_rejected(pooling_worker):
    runner, execute = pooling_worker
    runner.execute_model.return_value = object()
    with pytest.raises(AssertionError):
        execute()
