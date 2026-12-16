# Copyright (c) 2026 BAAI. All rights reserved.

"""Check the host-side tensor and stream contract of NVIDIA FlagCX collectives."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
from torch.distributed import ReduceOp

from tests.utils.device_utils import get_backend

pytestmark = pytest.mark.skipif(
    get_backend() not in {"cpu", "nvidia"}, reason="CPU/NVIDIA FlagCX bindings"
)


@pytest.fixture
def communicator(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_fl.distributed.device_communicators import flagcx

    # There is no native communicator in these CPU cases. Record the ABI
    # boundary while exercising the real tensor slicing and stream lifecycle.
    native = Mock(
        spec_set=[
            "adaptor_stream_copy",
            "adaptor_stream_free",
            "flagcxAllGather",
            "flagcxAllReduce",
            "flagcxBroadcast",
            "flagcxGroupEnd",
            "flagcxGroupStart",
            "flagcxRecv",
            "flagcxReduce",
            "flagcxReduceScatter",
            "flagcxSend",
        ]
    )
    native.adaptor_stream_copy.return_value = "flagcx-stream"
    stream = object()
    monkeypatch.setattr(flagcx, "current_stream", lambda: stream)
    monkeypatch.setattr(flagcx, "buffer_type", lambda address=0: address)
    monkeypatch.setattr(
        flagcx, "flagcxDataTypeEnum", SimpleNamespace(from_torch=lambda dtype: dtype)
    )
    monkeypatch.setattr(
        flagcx, "flagcxRedOpTypeEnum", SimpleNamespace(from_torch=lambda op: op)
    )
    comm = object.__new__(flagcx.PyFlagcxCommunicator)
    comm.device = torch.device("cpu")
    comm.rank = 1
    comm.disabled = False
    comm.comm = object()
    comm.flagcx = native
    return comm, native, stream


def test_all_gatherv_broadcasts_into_consecutive_output_slices(communicator):
    comm, native, stream = communicator
    local = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    output = torch.empty(4, 2)

    comm.all_gatherv(output, local, sizes=[1, 3])

    assert native.mock_calls == [
        call.adaptor_stream_copy(stream),
        call.flagcxGroupStart(),
        call.flagcxBroadcast(
            local.data_ptr(),
            output[0].data_ptr(),
            2,
            local.dtype,
            0,
            comm.comm,
            "flagcx-stream",
        ),
        call.flagcxBroadcast(
            local.data_ptr(),
            output[1].data_ptr(),
            6,
            local.dtype,
            1,
            comm.comm,
            "flagcx-stream",
        ),
        call.flagcxGroupEnd(),
        call.adaptor_stream_free("flagcx-stream"),
    ]


def test_all_gatherv_rejects_output_with_incompatible_leading_size(communicator):
    comm, native, _ = communicator

    with pytest.raises(AssertionError):
        comm.all_gatherv(torch.empty(3, 2), torch.empty(3, 2), sizes=[1, 3])

    assert native.mock_calls == []


def test_reduce_scatterv_reduces_each_input_slice_to_its_owner(communicator):
    comm, native, _ = communicator
    explicit_stream = object()
    source = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    output = torch.empty(3, 2)

    comm.reduce_scatterv(
        output, source, sizes=[1, 3], op=ReduceOp.MAX, stream=explicit_stream
    )

    assert native.mock_calls == [
        call.adaptor_stream_copy(explicit_stream),
        call.flagcxGroupStart(),
        call.flagcxReduce(
            source[0].data_ptr(),
            output.data_ptr(),
            2,
            source.dtype,
            ReduceOp.MAX,
            0,
            comm.comm,
            "flagcx-stream",
        ),
        call.flagcxReduce(
            source[1].data_ptr(),
            output.data_ptr(),
            6,
            source.dtype,
            ReduceOp.MAX,
            1,
            comm.comm,
            "flagcx-stream",
        ),
        call.flagcxGroupEnd(),
        call.adaptor_stream_free("flagcx-stream"),
    ]


@pytest.mark.parametrize(
    ("name", "output_rows", "native_name", "count"),
    [
        ("all_gather", 8, "flagcxAllGather", 8),
        ("reduce_scatter", 2, "flagcxReduceScatter", 4),
    ],
)
def test_uniform_collectives_use_tensor_element_counts(
    communicator, name, output_rows, native_name, count
):
    comm, native, stream = communicator
    source = torch.arange(8).reshape(4, 2)
    output = torch.empty(output_rows, 2, dtype=source.dtype)
    prefix = (source.data_ptr(), output.data_ptr(), count, source.dtype)
    if name == "reduce_scatter":
        prefix += (ReduceOp.SUM,)

    getattr(comm, name)(output, source)

    assert native.mock_calls == [
        call.adaptor_stream_copy(stream),
        getattr(call, native_name)(*prefix, comm.comm, "flagcx-stream"),
        call.adaptor_stream_free("flagcx-stream"),
    ]


@pytest.mark.parametrize(
    ("name", "native_name"), [("send", "flagcxSend"), ("recv", "flagcxRecv")]
)
def test_point_to_point_passes_peer_rank_and_releases_stream(
    communicator, name, native_name
):
    comm, native, stream = communicator
    tensor = torch.arange(4, dtype=torch.float32)

    getattr(comm, name)(tensor, 0)

    assert native.mock_calls == [
        call.adaptor_stream_copy(stream),
        getattr(call, native_name)(
            tensor.data_ptr(), 4, tensor.dtype, 0, comm.comm, "flagcx-stream"
        ),
        call.adaptor_stream_free("flagcx-stream"),
    ]


@pytest.mark.parametrize("root", [0, 1])
def test_broadcast_only_passes_send_storage_on_root(communicator, root):
    comm, native, stream = communicator
    tensor = torch.arange(4, dtype=torch.float32)

    comm.broadcast(tensor, root)

    assert native.mock_calls == [
        call.adaptor_stream_copy(stream),
        call.flagcxBroadcast(
            tensor.data_ptr() if root == comm.rank else 0,
            tensor.data_ptr(),
            4,
            tensor.dtype,
            root,
            comm.comm,
            "flagcx-stream",
        ),
        call.adaptor_stream_free("flagcx-stream"),
    ]


def test_all_reduce_frees_stream_when_native_launch_raises(communicator):
    comm, native, stream = communicator
    source = torch.ones(2, 3)
    output = torch.empty_like(source)
    native.flagcxAllReduce.side_effect = RuntimeError("collective launch failed")

    with pytest.raises(RuntimeError, match="collective launch failed"):
        comm.all_reduce(source, output)

    assert native.mock_calls == [
        call.adaptor_stream_copy(stream),
        call.flagcxAllReduce(
            source.data_ptr(),
            output.data_ptr(),
            6,
            source.dtype,
            ReduceOp.SUM,
            comm.comm,
            "flagcx-stream",
        ),
        call.adaptor_stream_free("flagcx-stream"),
    ]


def test_collectives_skip_native_launch_on_traced_output(communicator):
    comm, native, _ = communicator
    source = torch.ones((2, 3))
    traced_output = torch.empty_like(source, device="meta")

    comm.all_gather(traced_output, source)
    comm.all_gatherv(traced_output, source, sizes=[1, 1])
    comm.reduce_scatter(traced_output, source)
    comm.reduce_scatterv(traced_output, source, sizes=[1, 1])
    reduced = comm.all_reduce(source, traced_output)

    assert reduced.shape == source.shape
    assert reduced.dtype == source.dtype
    assert native.mock_calls == []
