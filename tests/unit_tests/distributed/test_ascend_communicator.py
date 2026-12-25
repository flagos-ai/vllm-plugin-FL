# SPDX-License-Identifier: Apache-2.0
"""Check vLLM's variable-size MoE collective contracts on Ascend."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("vllm")

import vllm.config

from vllm_fl.distributed.ascend_communicator import AscendAgRsCommunicator
from vllm_fl.platform import PlatformFL


def test_select_ascend_ag_rs(monkeypatch):
    platform = SimpleNamespace(vendor_name="ascend", dist_backend="hccl")
    text = SimpleNamespace(model_type="deepseek_v4")
    parallel = SimpleNamespace(
        enable_expert_parallel=True,
        data_parallel_size=2,
        all2all_backend="allgather_reducescatter",
    )
    config = SimpleNamespace(
        use_v2_model_runner=True,
        model_config=SimpleNamespace(hf_text_config=text),
        parallel_config=parallel,
    )
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
    select = PlatformFL.get_device_communicator_cls.__func__
    assert select(platform) == (
        "vllm_fl.distributed.ascend_communicator.AscendAgRsCommunicator"
    )
    for obj, name, value in (
        (platform, "vendor_name", "nvidia"),
        (text, "model_type", "llama"),
        (parallel, "enable_expert_parallel", False),
        (parallel, "data_parallel_size", 1),
        (parallel, "all2all_backend", "deepep_high_throughput"),
        (config, "use_v2_model_runner", False),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, name, value)
            assert select(platform).endswith(".CudaCommunicator")


@pytest.fixture
def comm():
    communicator = object.__new__(AscendAgRsCommunicator)
    communicator.world_size = 2
    communicator.rank_in_group = 1
    communicator.device_group = object()
    return communicator


def test_gather_uneven_and_empty_ranks(comm):
    comm.all_gather = Mock(return_value=torch.tensor([[1], [2], [3], [0]]))
    row = torch.tensor([[3]])
    (actual,) = comm.all_gatherv([row], sizes=[2, 1])
    torch.testing.assert_close(actual, torch.tensor([[1], [2], [3]]))
    torch.testing.assert_close(
        comm.all_gather.call_args.args[0], torch.tensor([[3], [0]])
    )
    empty = row[:0]
    torch.testing.assert_close(
        comm.all_gatherv(empty, sizes=[2, 0]), torch.tensor([[1], [2]])
    )


def test_scatter_uneven_into_output(comm, monkeypatch):
    def scatter(out, packed, group):
        assert group is comm.device_group
        torch.testing.assert_close(packed, torch.tensor([1, 2, 3, 0]))
        out.copy_(torch.tensor([9, 0]))

    monkeypatch.setattr(torch.distributed, "reduce_scatter_tensor", scatter)
    output = torch.full((1,), -1)
    actual = comm.reduce_scatterv_into_output(
        torch.tensor([1, 2, 3]), output, dim=0, sizes=[2, 1]
    )
    assert actual is output
    assert output.item() == 9


def test_validate_every_tensor_before_communication(comm, monkeypatch):
    comm.all_gather = Mock()
    with pytest.raises(ValueError, match="local rank"):
        comm.all_gatherv([torch.ones(1), torch.ones(2)], sizes=[2, 1])
    comm.all_gather.assert_not_called()

    scatter = Mock(side_effect=RuntimeError("collective failed"))
    monkeypatch.setattr(torch.distributed, "reduce_scatter_tensor", scatter)
    with pytest.raises(ValueError, match="sum"):
        comm.reduce_scatterv(torch.ones(4), sizes=[2, 1])
    scatter.assert_not_called()
    with pytest.raises(RuntimeError, match="collective failed"):
        comm.reduce_scatterv(torch.ones(3), sizes=[2, 1])
    scatter.assert_called_once()
