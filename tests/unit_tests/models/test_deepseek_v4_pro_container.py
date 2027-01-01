# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Offline checks of the four-stage C550 entry point."""

import os
import shlex
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parents[3] / "examples/deepseek_v4_pro_k7b"


class TestContainer(unittest.TestCase):
    def launch(self, rank, profile, *args, script=HERE / "launch.sh"):
        return subprocess.run(
            ["bash", str(script), "--dry-run", *args],
            text=True,
            capture_output=True,
            env=dict(
                PATH=os.environ["PATH"],
                PYTHONPATH="/unrelated",
                NODE_RANK=str(rank),
                NODE_IP=f"192.0.2.{rank + 1}",
                MASTER_ADDR="192.0.2.1",
                IFACE="test0",
                ROCE_HCA="rdma0,rdma1",
                PROFILE=profile,
                RUN_DIR="/output/trial",
            ),
        )

    def test_launch_selects_only_a_valid_tree_install(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            # Redirect the image filesystem and observe the environment at exec.
            script = root / "examples" / HERE.name / "launch.sh"
            script.parent.mkdir(parents=True)
            script.write_text(
                (HERE / "launch.sh").read_text().replace("/opt/", f"{root}/opt/")
            )
            python = root / "opt/conda/bin/python"
            python.parent.mkdir(parents=True)
            python.symlink_to(sys.executable)
            (root / "examples/deepseek_v4_pro_metax.py").write_text(
                "import os\nprint(os.environ['PYTHONPATH'])\n"
            )
            public = self.launch(0, "short", script=script)
            self.assertEqual(public.returncode, 0, public.stderr)
            self.assertNotIn("/unrelated", public.stdout)
            self.assertNotIn("k7b-tree", public.stdout)

            tree = root / "opt/k7b-tree"
            info = tree / "flagtree-0.7.0+metax.dist-info"
            info.mkdir(parents=True)
            metadata = info / "METADATA"
            metadata.write_text("Name: flagtree\nVersion: 0.7.0+metax\n")
            # Finding distribution metadata alone must not permit system Triton.
            other = root / "opt/k7b-src/FlagGems/src/triton"
            other.mkdir(parents=True)
            (other / "__init__.py").touch()
            wrong_path = self.launch(0, "short", script=script)
            self.assertNotEqual(wrong_path.returncode, 0)
            self.assertIn("Expected the archived Triton package", wrong_path.stderr)
            (tree / "triton").mkdir()
            (tree / "triton/__init__.py").touch()
            archive = self.launch(0, "short", script=script)
            self.assertEqual(archive.returncode, 0, archive.stderr)
            self.assertEqual(archive.stdout, f"{tree}:{public.stdout}")
            metadata.write_text("Name: flagtree\nVersion: 0.7.0+metax.git317a0249\n")
            self.assertNotEqual(self.launch(0, "short", script=script).returncode, 0)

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
