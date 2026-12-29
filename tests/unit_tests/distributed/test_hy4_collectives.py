# SPDX-License-Identifier: Apache-2.0

import sys
from contextlib import nullcontext
from ctypes import Structure, c_uint8
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from vllm_fl.distributed import hy4_collectives as module


def _test_communicator():
    communicator = module.MetaXCudaCommunicator.__new__(module.MetaXCudaCommunicator)
    communicator.unique_name = "tp:0"
    communicator.world_size = 8
    communicator.device = torch.device("cpu")
    communicator.cpu_group = object()
    communicator.device_group = object()
    communicator.pynccl_comm = None
    return communicator


def test_configure_applies_only_to_opt_in_tp_communicator(monkeypatch):
    communicator = _test_communicator()
    group = Mock(return_value=SimpleNamespace(device_communicator=communicator))
    monkeypatch.setattr(module, "get_tp_group", group)
    monkeypatch.setattr(module, "compact915_enabled", bool)
    gather = Mock()
    create = Mock(return_value=gather)
    monkeypatch.setattr(module._FlagCXAllGather, "create", create)

    module.configure_hy4_collectives(False)
    group.assert_not_called()
    communicator.unique_name = "pp:0"
    module.configure_hy4_collectives(True)
    create.assert_not_called()
    communicator.unique_name = "tp:0"
    module.configure_hy4_collectives(True)
    module.configure_hy4_collectives(True)
    create.assert_called_once_with(
        communicator.cpu_group, communicator.device_group, communicator.device, 8
    )
    assert communicator._flagcx_all_gather is gather


@pytest.mark.parametrize("opt_in", [False, True])
@pytest.mark.parametrize("available", [False, True])
def test_hy4_all_reduce_dispatch_and_aliasing(monkeypatch, opt_in, available):
    communicator = _test_communicator()
    communicator._hy4_collectives = opt_in
    stream = object()
    monkeypatch.setattr(module, "compact915_enabled", lambda: opt_in)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    fast_reduce = Mock(side_effect=lambda value, stream: value + 2)
    communicator.pynccl_comm = SimpleNamespace(
        available=available, disabled=not available, all_reduce=fast_reduce
    )
    monkeypatch.setattr(communicator, "_supports_hy4_tensor", lambda tensor: True)
    parent_reduce = Mock(side_effect=lambda self, value: value.add_(1))
    monkeypatch.setattr(
        module.CudaCommunicator,
        "all_reduce",
        lambda self, value: parent_reduce(self, value),
    )

    tensor = torch.ones(2)
    output = communicator.all_reduce(tensor)

    if opt_in and available:
        fast_reduce.assert_called_once_with(tensor, stream=stream)
        parent_reduce.assert_not_called()
        torch.testing.assert_close(output, torch.full((2,), 3.0))
    else:
        fast_reduce.assert_not_called()
        parent_reduce.assert_called_once()
        torch.testing.assert_close(output, torch.full((2,), 2.0))
    assert (output is tensor) is not opt_in
    if opt_in:
        torch.testing.assert_close(tensor, torch.ones(2))


@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("capturing", [False, True])
def test_hy4_all_gather_concat_and_capture_fallback(monkeypatch, dim, capturing):
    communicator = _test_communicator()
    tensor = torch.arange(6).reshape(2, 3).float()
    rank_inputs = [tensor + rank * 10 for rank in range(8)]
    gather = Mock(side_effect=lambda out, src: out.copy_(torch.stack(rank_inputs)))
    communicator._flagcx_all_gather = SimpleNamespace(gather=gather)
    monkeypatch.setattr(communicator, "_supports_hy4_tensor", lambda tensor: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    native_gather = Mock(return_value=torch.cat(rank_inputs, dim))
    monkeypatch.setattr(
        module.CudaCommunicator,
        "all_gather",
        lambda self, value, dim: native_gather(self, value, dim),
    )

    torch.testing.assert_close(
        communicator.all_gather(tensor, dim), torch.cat(rank_inputs, dim)
    )
    if capturing:
        native_gather.assert_called_once_with(communicator, tensor, dim)
        gather.assert_not_called()
    else:
        native_gather.assert_not_called()
        gather.assert_called_once()


@pytest.mark.parametrize(
    "available,local,valid_id",
    [(False, True, True), (True, False, True), (True, True, False), (True, True, True)],
)
def test_flagcx_gather_group_initialization(monkeypatch, available, local, valid_id):
    class UniqueID(Structure):
        _fields_ = [("value", c_uint8 * 16)]

    communicator = _test_communicator()
    identifier = UniqueID((c_uint8 * 16)(*range(16)))
    library = SimpleNamespace(
        flagcxGetUniqueId=Mock(return_value=identifier if valid_id else b""),
        flagcxCommInitRank=Mock(return_value="local-comm"),
    )
    flagcx = ModuleType("flagcx")
    flagcx.api = SimpleNamespace(FLAGCXLibrary=lambda: library, flagcxUniqueId=UniqueID)
    monkeypatch.setitem(sys.modules, "flagcx", flagcx)
    monkeypatch.setenv("FLAGCX_USE_HETERO_COMM", "1")
    monkeypatch.setenv("FLAGCX_UNIRUNNER_ALGO", "8")
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(
        module.dist, "get_backend", lambda group: module.dist.Backend.GLOO
    )
    monkeypatch.setattr(
        module.dist, "get_process_group_ranks", lambda group: list(range(8))
    )
    monkeypatch.setattr(module.dist, "get_rank", lambda group: 0)
    consensus = Mock(side_effect=lambda tensor, **kwargs: tensor.fill_(int(available)))
    monkeypatch.setattr(module.dist, "all_reduce", consensus)
    monkeypatch.setattr(module.dist, "broadcast", Mock())
    monkeypatch.setattr(module, "in_the_same_node_as", lambda group: [local] * 8)

    gather = module._FlagCXAllGather.create(
        communicator.cpu_group, communicator.device_group, communicator.device, 8
    )

    consensus.assert_called_once()
    if available and local and valid_id:
        assert gather.comm == "local-comm"
        size, shared_id, rank = library.flagcxCommInitRank.call_args.args
        assert (size, bytes(shared_id), rank) == (8, bytes(identifier), 0)
    else:
        assert gather is None
        library.flagcxCommInitRank.assert_not_called()


def test_flagcx_gather_waits_for_stream_and_releases_adapter(monkeypatch):
    calls = Mock()
    calls.adaptor_stream_copy.return_value = "adapter"
    stream = SimpleNamespace(cuda_stream=123, synchronize=calls.synchronize)
    library = SimpleNamespace(
        adaptor_stream_copy=calls.adaptor_stream_copy,
        adaptor_stream_free=calls.adaptor_stream_free,
        flagcxAllGather=calls.flagcxAllGather,
        flagcxCommDestroy=calls.flagcxCommDestroy,
    )
    api = SimpleNamespace(
        buffer_type=lambda pointer: pointer,
        flagcxDataTypeEnum=SimpleNamespace(from_torch=lambda dtype: dtype),
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    source = torch.zeros(4)
    output = torch.empty(8, 4)
    gather = module._FlagCXAllGather(api, library, "comm", source.device)

    gather.gather(output, source)
    gather.gather(output, source)
    communicator = _test_communicator()
    communicator._flagcx_all_gather = gather
    monkeypatch.setattr(
        module.CudaCommunicator, "destroy", lambda self: calls.destroy()
    )
    communicator.destroy()

    enqueue = call.flagcxAllGather(
        source.data_ptr(), output.data_ptr(), 4, source.dtype, "comm", "adapter"
    )
    assert calls.mock_calls == [
        call.adaptor_stream_copy(stream),
        call.synchronize(),
        enqueue,
        call.synchronize(),
        call.synchronize(),
        enqueue,
        call.synchronize(),
        call.synchronize(),
        call.adaptor_stream_free("adapter"),
        call.flagcxCommDestroy("comm"),
        call.destroy(),
    ]
    assert communicator._flagcx_all_gather is None
