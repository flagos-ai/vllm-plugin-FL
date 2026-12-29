# SPDX-License-Identifier: Apache-2.0
"""Exercise in-container entry points without network, Docker or accelerators."""

import os
import runpy
import shlex
import signal
import subprocess
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

EXAMPLE = Path(__file__).resolve().parents[3] / "examples/hy4_c550"
START = runpy.run_path(str(EXAMPLE / "startup.py"))


class TestContainer(unittest.TestCase):
    def test_final_defaults_in_both_stages(self):
        for rank in (0, 1):
            env = dict(
                PATH=os.environ["PATH"],
                NODE_RANK=str(rank),
                NODE_IP=f"192.0.2.{rank + 1}",
                MASTER_ADDR="192.0.2.1",
                SOCKET_IFNAME="test0",
                ROCE_HCA="rdma0",
                HY4_PROFILE="eager",
            )
            out = subprocess.check_output(
                ["bash", str(EXAMPLE / "launch.sh"), "--dry-run"], text=True, env=env
            )
            profile, args = out.splitlines()
            self.assertIn("HY4_PROFILE=compact915-final", profile)
            self.assertIn("VLLM_FL_HY4_FINAL=1", profile)
            cmd = shlex.split(args)
            self.assertEqual(cmd[:3], ["vllm", "serve", "/model"])
            for flag, value in {
                "--tensor-parallel-size": "8",
                "--pipeline-parallel-size": "2",
                "--max-model-len": "66560",
                "--port": "8058",
                "--master-port": "29658",
            }.items():
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            self.assertEqual("--headless" in cmd, bool(rank))

    def test_reject_mismatched_addresses_or_ports(self):
        env = dict(NODE_IP="192.0.2.1", MASTER_ADDR="192.0.2.1", NODE_RANK="1")
        with self.assertRaises(ValueError):
            START["check_network"](env)
        env.update(NODE_RANK="0", MASTER_PORT="8058", PORT="8058")
        with self.assertRaises(ValueError):
            START["check_network"](env)

    def test_health_requires_200(self):
        with patch("http.client.HTTPConnection") as client:
            for status in (200, 302, 503):
                conn = client.return_value
                conn.getresponse.return_value.status = status
                ready = START["healthy"]("192.0.2.1", 8058)
                self.assertEqual(ready, status == 200)
                conn.request.assert_called_with("GET", "/health")
                conn.close.assert_called()

    def test_startup_only_cleans_up_its_own_group(self):
        fn = START["check_startup"]
        probe = Mock(return_value=True)
        with (
            patch("subprocess.Popen") as popen,
            patch("os.killpg") as stop,
            patch("signal.signal"),
            patch("time.sleep"),
            patch.dict(fn.__globals__, healthy=probe),
        ):
            process = popen.return_value
            process.pid = 1122
            process.poll.return_value = None
            fn("1", "192.0.2.1", 8058)
            probe.assert_called_once_with("192.0.2.1", 8058)
            self.assertTrue(popen.call_args.kwargs["start_new_session"])
            stop.assert_any_call(1122, signal.SIGTERM)
            process.poll.return_value = 1
            with self.assertRaises(RuntimeError):
                fn("0", "192.0.2.1", 8058)
            probe.assert_called_once()
