# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: CommunicatorFL collective shapes.

``vllm_fl/distributed/communicator.py`` (156 missing statements) holds the
FlagCX collective wrappers. The tensor-shape math (dims, chunks,
movedim reshapes, size checks) runs verbatim on CPU with the pyflagcx
communicator replaced by a recording double that writes the "collective
output" into the pre-allocated output tensor; assertions verify both the
shapes handed to the double and the returned reshapes.
"""

from __future__ import annotations

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

comm_mod = pytest.importorskip("vllm_fl.distributed.communicator")

import vllm_fl.distributed.communicator as c


def _comm(world_size: int = 2, rank: int = 0, **attrs) -> NS:
    """A CommunicatorFL-shaped double with a recording flagcx double."""

    class FakeFlagcx:
        def __init__(self):
            self.calls = []
            self.disabled = False

        def all_reduce(self, t):
            self.calls.append(("all_reduce", tuple(t.shape)))
            return t  # success path: same tensor back

        def all_reduce_fail(self, t):
            self.calls.append(("all_reduce", tuple(t.shape)))
            return None  # forces the torch fallback arm

        def all_gather(self, out, inp):
            self.calls.append(("all_gather", tuple(out.shape), tuple(inp.shape)))
            # broadcast the flat input values into the flat output shape
            flat_out = out.reshape(-1)
            flat_out.copy_(inp.reshape(-1)[0].expand(flat_out.shape))

        def reduce_scatter(self, out, inp):
            self.calls.append(("reduce_scatter", tuple(out.shape), tuple(inp.shape)))
            out.copy_(inp[: out.shape[0]])

        def reduce_scatterv(self, out, inp, sizes=None):
            self.calls.append(
                ("reduce_scatterv", tuple(out.shape), tuple(inp.shape), tuple(sizes))
            )
            start = sum(sizes[:rank])
            out.copy_(inp[start : start + out.shape[0]])

        def broadcast(self, t, src):
            self.calls.append(("broadcast", tuple(t.shape), src))

        def send(self, t, dst):
            self.calls.append(("send", tuple(t.shape), dst))

        def recv(self, t, src):
            self.calls.append(("recv", tuple(t.shape), src))

        def group_start(self):
            self.calls.append(("group_start",))

        def group_end(self):
            self.calls.append(("group_end",))

    comm = NS(
        world_size=world_size,
        rank_in_group=rank,
        cpu_group=Mock(),
        device_group=Mock(),
        device=torch.device("cpu"),
        pyflagcx_comm=FakeFlagcx(),
        use_all2all=False,
        all2all_manager=None,
    )
    for key, value in attrs.items():
        setattr(comm, key, value)
    return comm


class TestAllReduceStage4:
    def test_success_path_returns_tensor(self):
        comm = _comm()
        t = torch.ones(4)
        out = c.CommunicatorFL.all_reduce(comm, t)
        assert out is t
        assert comm.pyflagcx_comm.calls == [("all_reduce", (4,))]

    def test_none_falls_back_to_clone(self, monkeypatch):
        comm = _comm()
        comm.pyflagcx_comm.all_reduce = comm.pyflagcx_comm.all_reduce_fail
        t = torch.ones(4)
        reduced = []
        monkeypatch.setattr(
            torch.distributed, "all_reduce", lambda x, group=None: reduced.append(x)
        )
        out = c.CommunicatorFL.all_reduce(comm, t)
        # fallback clones so the input stays untouched
        assert out is not t
        assert torch.equal(out, t)
        assert len(reduced) == 1


class TestAllGatherStage4:
    def test_world_size_one_returns_input(self):
        comm = _comm(world_size=1)
        t = torch.ones(2, 3)
        assert c.CommunicatorFL.all_gather(comm, t) is t

    def test_disabled_falls_back_to_base(self, monkeypatch):
        comm = _comm()
        comm.pyflagcx_comm.disabled = True
        monkeypatch.setattr(
            c.DeviceCommunicatorBase,
            "all_gather",
            Mock(return_value="BASE"),
        )
        assert c.CommunicatorFL.all_gather(comm, torch.ones(2)) == "BASE"

    def test_dim_reshape_math(self):
        comm = _comm(world_size=2)
        t = torch.arange(6).reshape(2, 3)
        out = c.CommunicatorFL.all_gather(comm, t, dim=1)
        assert out.shape == (2, 6)
        assert comm.pyflagcx_comm.calls[0][0] == "all_gather"

    def test_negative_dim_normalized(self):
        comm = _comm(world_size=2)
        t = torch.arange(6).reshape(2, 3)
        out = c.CommunicatorFL.all_gather(comm, t, dim=-1)
        assert out.shape == (2, 6)


class TestReduceScatterStage4:
    def test_even_split_shape_math(self):
        comm = _comm(world_size=2, rank=0)
        t = torch.arange(8).reshape(4, 2)
        out = c.CommunicatorFL.reduce_scatter(comm, t, dim=0)
        assert out.shape == (2, 2)
        assert comm.pyflagcx_comm.calls[0][0] == "reduce_scatter"

    def test_dim_one_moves(self):
        comm = _comm(world_size=2, rank=1)
        t = torch.arange(8).reshape(2, 4)
        out = c.CommunicatorFL.reduce_scatter(comm, t, dim=1)
        assert out.shape == (2, 2)


class TestReduceScattervStage4:
    def test_sized_split_takes_rank_chunk(self):
        comm = _comm(world_size=2, rank=1)
        t = torch.arange(6).reshape(6, 1)
        out = c.CommunicatorFL.reduce_scatterv(comm, t, dim=0, sizes=[2, 4])
        assert out.shape == (4, 1)
        call = comm.pyflagcx_comm.calls[0]
        assert call[0] == "reduce_scatterv"

    def test_no_sizes_even_split(self):
        comm = _comm(world_size=2, rank=0)
        t = torch.arange(6).reshape(6, 1)
        out = c.CommunicatorFL.reduce_scatterv(comm, t, dim=0)
        assert out.shape == (3, 1)
        assert comm.pyflagcx_comm.calls[0][0] == "reduce_scatter"


class TestSendRecvBroadcastStage4:
    def test_send_delegates_with_default_dst(self):
        comm = _comm(world_size=4, rank=2)
        t = torch.ones(3)
        c.CommunicatorFL.send(comm, t)  # dst None -> (2+1) % 4 = 3
        assert comm.pyflagcx_comm.calls == [("send", (3,), 3)]

    def test_send_explicit_dst(self):
        comm = _comm()
        t = torch.ones(3)
        c.CommunicatorFL.send(comm, t, dst=0)
        assert comm.pyflagcx_comm.calls == [("send", (3,), 0)]

    def test_recv_default_src(self):
        comm = _comm(world_size=4, rank=2)
        out = c.CommunicatorFL.recv(comm, torch.Size([3]), torch.float32)
        assert out.shape == (3,)
        assert comm.pyflagcx_comm.calls == [("recv", (3,), 1)]

    def test_broadcast_uses_flagcx_when_enabled(self):
        comm = _comm()
        t = torch.ones(3)
        out = c.CommunicatorFL.broadcast(comm, t, src=0)
        assert out is t
        assert comm.pyflagcx_comm.calls == [("broadcast", (3,), 0)]


class TestDestroyStage4:
    def test_destroy_clears_comms(self):
        comm = _comm()
        mgr = Mock()
        comm.all2all_manager = mgr
        c.CommunicatorFL.destroy(comm)
        assert comm.pyflagcx_comm is None
        assert comm.all2all_manager is None
        mgr.destroy.assert_called_once()

    def test_destroy_txda_destroys_flagcx(self):
        comm = _comm()
        comm.device = NS(type="txda")
        destroyed = []
        comm.pyflagcx_comm.destroy = lambda: destroyed.append(True)
        c.CommunicatorFL.destroy(comm)
        assert destroyed == [True]

    def test_checkpoint_hooks_delegate(self):
        comm = _comm()
        mgr = Mock()
        comm.all2all_manager = mgr
        c.CommunicatorFL.checkpoint_prepare(comm)
        mgr.checkpoint_prepare.assert_called_once()
        c.CommunicatorFL.checkpoint_restore(comm)
        mgr.checkpoint_restore.assert_called_once()
