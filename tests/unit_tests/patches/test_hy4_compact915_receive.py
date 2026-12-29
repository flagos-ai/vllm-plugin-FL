# SPDX-License-Identifier: Apache-2.0
"""Exercise the HY4 vLLM 0.24 wire protocol without a device or a process group."""

import runpy
import sys
import unittest
from collections import namedtuple
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

ROOT = Path(__file__).resolve().parents[3] / "vllm_fl"
Header = namedtuple("Header", ["device", "dtype", "size"])


class TestFinalReceive(unittest.TestCase):
    def setUp(self):
        self.dist = Mock()
        self.cuda = Mock()
        self.cuda.device.return_value = nullcontext()
        self.cuda.is_current_stream_capturing.return_value = False
        torch = SimpleNamespace(
            distributed=self.dist, cuda=self.cuda, bfloat16="bf16", int32="i32"
        )
        modules = {
            "torch": torch,
            "torch.distributed": self.dist,
            "vllm.distributed.parallel_state": SimpleNamespace(
                TensorMetadata=Header, get_tp_group=Mock(), in_the_same_node_as=Mock()
            ),
            "vllm.distributed.device_communicators.cuda_communicator": (
                SimpleNamespace(CudaCommunicator=object)
            ),
            "vllm.logger": SimpleNamespace(init_logger=Mock()),
            "vllm_fl.models.hy4.compact915": SimpleNamespace(compact915_enabled=Mock()),
        }
        with patch.dict(sys.modules, modules):
            ops = runpy.run_path(str(ROOT / "distributed/hy4_collectives.py"))
            self.comm = ops["MetaXCudaCommunicator"]()
            self.comm.device_group = object()
            sys.modules["vllm_fl.distributed.hy4_collectives"] = SimpleNamespace(
                gather_hy4_streams=ops["gather_hy4_streams"]
            )
            self.receive = runpy.run_path(str(ROOT / "worker/hy4_pp_receive.py"))[
                "receive_final"
            ]

        self.pp = Mock(
            world_size=2, rank_in_group=1, ranks=[3, 11], use_cpu_custom_send_recv=False
        )
        self.tp = SimpleNamespace(
            world_size=8,
            rank_in_group=3,
            ranks=list(range(8, 16)),
            device_group=self.comm.device_group,
            device_communicator=self.comm,
        )
        self.buffer = MagicMock(
            shape=(2048, 24576), ndim=2, dtype="bf16", device="cuda:3", is_cuda=True
        )
        self.runner = SimpleNamespace(
            intermediate_tensors={"streams": self.buffer}, device=self.buffer.device
        )
        self.flags = {"hy4_topk": False}

    def prepare(self, rows):
        self.pp.recv_object.return_value = [
            ("streams", Header("cuda", "bf16", (rows, 24576))),
            ("hy4_topk", Header("cuda", "i32", (rows, 2048))),
        ]
        self.target = self.buffer.__getitem__.return_value
        self.target.numel.return_value = rows * 24576
        self.shard, self.topk = object(), object()
        self.buffer.new_empty.side_effect = [self.shard, self.topk]

    def recv(self):
        return self.receive(self.runner, self.pp, self.tp, self.flags)

    def test_fixed_input_and_independent_shard(self):
        self.comm._hy4_collectives = True
        gather = self.comm._flagcx_all_gather = Mock()
        for rows in (1, 16, 17, 2048):
            self.prepare(rows)
            trace = Mock()
            trace.attach_mock(self.dist.irecv, "receive")
            trace.attach_mock(gather.gather, "gather")
            self.assertEqual(
                self.recv(), {"streams": self.target, "hy4_topk": self.topk}
            )
            self.pp.recv_object.assert_called_with(src=0)
            self.buffer.__getitem__.assert_called_with(slice(None, rows))
            self.assertEqual(
                self.buffer.new_empty.call_args_list[-2:],
                [call((rows * 3072,)), call((rows, 2048), dtype="i32")],
            )
            self.assertEqual(
                trace.mock_calls,
                [
                    call.receive(self.shard, src=3, group=self.pp.device_group),
                    call.receive(self.topk, src=3, group=self.pp.device_group),
                    call.receive().wait(),
                    call.receive().wait(),
                    call.gather(self.target, self.shard),
                ],
            )
        self.dist.all_gather_into_tensor.assert_not_called()
        self.pp.recv_tensor_dict.assert_not_called()

    def test_mccl_uses_tp_and_stream_switch_waits_for_prior_forward(self):
        self.prepare(17)
        prior = self.runner._hy4_pp_stream = Mock()
        self.pp.recv_object.return_value.reverse()
        self.recv()
        self.cuda.current_stream.return_value.wait_stream.assert_called_once_with(prior)
        self.assertIs(self.dist.irecv.call_args_list[0].args[0], self.topk)
        self.dist.all_gather_into_tensor.assert_called_once_with(
            self.target.view(-1), self.shard, group=self.tp.device_group
        )

    def test_unhandled_protocol_falls_back_before_reading_header(self):
        self.pp.use_cpu_custom_send_recv = True
        self.assertIs(self.recv(), self.pp.recv_tensor_dict.return_value)
        self.pp.recv_tensor_dict.assert_called_once_with(
            all_gather_group=self.tp, all_gather_tensors=self.flags
        )
        self.pp.recv_object.assert_not_called()

    def test_invalid_header_never_posts_partial_receives(self):
        for rows in (0, 2049):
            self.prepare(rows)
            with self.assertRaises(ValueError):
                self.recv()
        self.prepare(16)
        self.pp.recv_object.return_value[1] = (
            "hy4_topk",
            Header("cuda", "i32", (17, 2048)),
        )
        with self.assertRaises(ValueError):
            self.recv()
        self.dist.irecv.assert_not_called()
        self.pp.recv_tensor_dict.assert_not_called()
        self.buffer.new_empty.assert_not_called()

    def test_graph_capture_cannot_start_pp_receive(self):
        self.cuda.is_current_stream_capturing.return_value = True
        with self.assertRaisesRegex(RuntimeError, "outside graph capture"):
            self.recv()
        self.pp.recv_object.assert_not_called()
