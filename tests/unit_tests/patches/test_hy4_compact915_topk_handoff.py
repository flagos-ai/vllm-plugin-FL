# SPDX-License-Identifier: Apache-2.0
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.sequence import IntermediateTensors

from vllm_fl.models.hy4 import attention, model
from vllm_fl.worker import model_runner, worker


def test_hy4_pp_topk_handoff_checks_partition_and_producer(monkeypatch):
    indexers = ["full"] * 78
    indexers[38:41] = ["shared"] * 3
    config = SimpleNamespace(
        index_topk=2048,
        num_hidden_layers=78,
        indexer_types=indexers,
    )
    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "39,39")
    attention.validate_hy4_parallel_config(config, 2, topk_handoff=True)
    with pytest.raises(ValueError, match="not transferred"):
        attention.validate_hy4_parallel_config(config, 2)

    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "40,38")
    with pytest.raises(ValueError, match="39/39 split"):
        attention.validate_hy4_parallel_config(config, 2, topk_handoff=True)

    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "39,39")
    indexers[39] = "full"
    with pytest.raises(ValueError, match="Unexpected HY4 top-k dependencies"):
        attention.validate_hy4_parallel_config(config, 2, topk_handoff=True)


def test_hy4_pp_topk_capture_reuses_storage_and_refreshes_padded_rows(monkeypatch):
    topk = torch.full((8, 2048), 17, dtype=torch.int32)
    backbone = SimpleNamespace(
        config=SimpleNamespace(hc_mult=2, hidden_size=4), topk_indices_buffer=topk
    )
    staging = model.HYV4Model.make_empty_intermediate_tensors(
        backbone, 8, torch.bfloat16, torch.device("cpu")
    )
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=8)
        ),
        intermediate_tensors=staging,
    )
    monkeypatch.setattr(model_runner, "is_residual_scattered_for_sp", lambda *_: False)
    sync = model_runner.ModelRunnerFL.sync_and_gather_intermediate_tensors

    captured = sync(runner, 4, None, False)["hy4_topk"]
    assert captured.data_ptr() == topk.data_ptr()
    assert torch.all(captured == -1)
    assert torch.all(topk[4:] == 17)

    received = torch.full((4, 2048), 55, dtype=torch.int32)
    incoming = IntermediateTensors(
        {"streams": torch.ones((4, 8), dtype=torch.bfloat16), "hy4_topk": received}
    )
    sync(runner, 4, incoming, True)
    torch.testing.assert_close(captured, received)
    received.fill_(6)
    sync(runner, 4, incoming, True)
    torch.testing.assert_close(captured, received)

    incoming.tensors["hy4_topk"] = received[:3]
    with pytest.raises(ValueError, match="every logical and padded row"):
        sync(runner, 4, incoming, True)
    sync(runner, 4, None, False)
    assert torch.all(captured == -1)


@pytest.mark.parametrize("first_rank", [True, False])
@pytest.mark.parametrize("enabled", [True, False])
def test_hy4_worker_preserves_rank_local_topk_transport(
    monkeypatch, first_rank, enabled
):
    tensors = {"streams": torch.zeros((4, 8))}
    if enabled:
        tensors["hy4_topk"] = torch.zeros((4, 2048), dtype=torch.int32)
    pp_group = SimpleNamespace(
        is_first_rank=first_rank,
        is_last_rank=not first_rank,
        send_tensor_dict=Mock(),
        recv_tensor_dict=Mock(return_value=tensors),
    )
    tp_group = object()
    monkeypatch.setattr(worker, "compact915_enabled", lambda _: enabled)
    monkeypatch.setattr(worker, "get_pp_group", lambda: pp_group)
    monkeypatch.setattr(worker, "get_tp_group", lambda: tp_group)
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            pass_config=SimpleNamespace(enable_sp=False)
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=2, distributed_executor_backend="mp"
        ),
    )
    runner = Mock()
    runner.execute_model.return_value = (
        IntermediateTensors(tensors) if first_rank else None
    )
    local_worker = SimpleNamespace(
        vllm_config=config,
        model_runner=runner,
        annotate_profile=lambda _: nullcontext(),
    )
    worker.WorkerFL.execute_model(
        local_worker, SimpleNamespace(total_num_scheduled_tokens=4)
    )
    expected = dict(
        all_gather_group=tp_group,
        all_gather_tensors={"hy4_topk": False} if enabled else {},
    )
    if first_rank:
        pp_group.send_tensor_dict.assert_called_once_with(tensors, **expected)
    else:
        pp_group.recv_tensor_dict.assert_called_once_with(**expected)
        _, intermediate = runner.execute_model.call_args.args
        assert intermediate.tensors is tensors
