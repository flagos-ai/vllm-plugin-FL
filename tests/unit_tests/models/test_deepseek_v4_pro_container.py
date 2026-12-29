# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Offline checks of the four-stage C550 entry point."""

import os
import shlex
import subprocess
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[3] / "examples/deepseek_v4_pro_k7b"


class TestContainer(unittest.TestCase):
    def launch(self, rank, profile, *args):
        return subprocess.run(
            ["bash", str(HERE / "launch.sh"), "--dry-run", *args],
            text=True,
            capture_output=True,
            env=dict(
                PATH=os.environ["PATH"],
                NODE_RANK=str(rank),
                NODE_IP=f"192.0.2.{rank + 1}",
                MASTER_ADDR="192.0.2.1",
                IFACE="test0",
                ROCE_HCA="rdma0,rdma1",
                PROFILE=profile,
                RUN_DIR="/output/trial",
            ),
        )

    def test_four_stages(self):
        for rank, profile, length in [
            (0, "short", 8192),
            (1, "mid", 17408),
            (2, "long", 66560),
            (3, "short", 8192),
        ]:
            result = self.launch(rank, profile)
            self.assertEqual(result.returncode, 0, result.stderr)
            cmd = shlex.split(result.stdout)
            self.assertIn("FL_DSV4_RANKS=/output/trial/workers", cmd)
            self.assertIn("MCCL_SOCKET_IFNAME=test0", cmd)
            self.assertEqual("--headless" in cmd, rank != 0)
            for flag, value in {
                "--nnodes": 4,
                "--node-rank": rank,
                "--tensor-parallel-size": 8,
                "--pipeline-parallel-size": 4,
                "--max-model-len": length,
                "--host": "127.0.0.1",
                "--port": 8000,
                "--master-port": 29500,
            }.items():
                self.assertEqual(cmd[cmd.index(flag) + 1], str(value))

    def test_trace_is_short_only(self):
        result = self.launch(0, "short", "--trace-dir", "/output/trial/trace")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--profiler-config", result.stdout)
        self.assertNotEqual(
            self.launch(0, "mid", "--trace-dir", "/trace").returncode, 0
        )
        self.assertNotEqual(self.launch(4, "short").returncode, 0)

    def test_installer_rejects_unintended_modes(self):
        result = subprocess.run(
            ["bash", str(HERE / "install.sh"), "--download-only"],
            capture_output=True,
        )
        self.assertEqual(result.returncode, 2)
