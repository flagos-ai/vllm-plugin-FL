# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for HY4 Final. This file also runs as a standalone script."""

import json
import os
import runpy
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "vllm_fl/models/hy4"
plan_prefill = runpy.run_path(str(MODEL / "c550/plan.py"))["plan_prefill"]
final_enabled = runpy.run_path(str(MODEL / "compact915.py"))["final_enabled"]


class TestFinal(unittest.TestCase):
    def test_kernel_opt_in_requires_both_flags(self):
        for compact, final in (("0", "1"), ("1", "0"), ("1", "1")):
            with patch.dict(
                os.environ, VLLM_FL_HY4_COMPACT915=compact, VLLM_FL_HY4_FINAL=final
            ):
                self.assertEqual(final_enabled(), compact == final == "1")

    def test_decode_prefix_does_not_inflate_prefill_bound(self):
        step = plan_prefill([0, 1, 6, 8], [66560, 2048, 2], 8, 1040)
        self.assertEqual((step.decode, step.path, step.width), (1, "union", 2048))
        self.assertEqual(step.requests, [1, 1, 2])
        self.assertEqual(
            [row[::8] for row in step.refs],
            [[1, 2, 3, 4], [5, -1, -1, -1], [6, 7, -1, -1]],
        )
        for row in step.refs:
            self.assertEqual(row, [idx for idx in row[::8] for _ in range(8)])

    def test_mixed_prefix_switches_route_without_widening_prefill(self):
        for decode, prefill, route, width in (
            (2048, 2048, "causal", 2048),
            (2049, 2048, "union", 2048),
            (66560, 2, "union", 512),
            (66560, 2049, "spatial", 2560),
            (66560, 4097, "direct", 4608),
        ):
            plan = plan_prefill([0, 1, 2, 4, 4], [8, decode, prefill, 0], 4, 1040)
            self.assertEqual((plan.decode, plan.path, plan.width), (2, route, width))
            self.assertEqual(plan.requests, [2])
            self.assertEqual(plan.refs[0][::8], [2, 3, -1, -1])

    def test_boundaries(self):
        for length, route, width in (
            (2048, "causal", 2048),
            (2049, "spatial", 2560),
            (4096, "spatial", 4096),
            (4097, "direct", 4608),
            (66560, "direct", 66560),
        ):
            p = plan_prefill([0, 2048], [length], 2048, 1040)
            self.assertEqual((p.path, p.width, len(p.refs)), (route, width, 512))

    def test_invalid_metadata_and_decode_only_fallback(self):
        for args in (
            ([0, 1, 2], [1, 2], 2, 2),
            ([0, 3, 4], [3, 1], 4, 1),
            ([0, 3], [2], 3, 1),
            ([0, 3], [65], 3, 1),
            ([0, 3], [4], 2, 1),
            ([0, 3], [66561], 3, 1041),
            ([0, 2049], [2049], 2049, 64),
        ):
            self.assertIsNone(plan_prefill(*args))

    def test_pack_membership(self):
        for size in range(2, 33):
            starts = [0, 1, size + 1, size + 5, 2 * size + 5]
            plan = plan_prefill(starts, [100, size, 4096, 66000], starts[-1], 1040)
            observed = []
            for req, group in zip(plan.requests, plan.refs):
                for row in group[::8]:
                    if row != -1:
                        self.assertTrue(starts[req] <= row < starts[req + 1])
                        observed.append(row)
            self.assertEqual(observed, list(range(1, starts[-1])))

    def launch(self, profile, rank, *args, **env):
        return subprocess.run(
            ["bash", str(ROOT / "examples/hy4_c550_serve.sh"), *args],
            env={
                **os.environ,
                "NODE_IP": "worker",
                "MASTER_ADDR": "head",
                "NODE_RANK": str(rank),
                "HY4_PROFILE": profile,
                "MODEL_DIR": "missing model",
                "SOCKET_IFNAME": "auto",
                "VLLM_FL_HY4_FINAL": "1",
                "MAX_MODEL_LEN": "",
                "GPU_MEMORY_UTILIZATION": "",
                **env,
            },
            capture_output=True,
            text=True,
            check=False,
        )

    def test_dry_run_profiles(self):
        for name in ("eager", "compact915", "compact915-final"):
            for rank in (0, 1):
                result = self.launch(name, rank, "--dry-run")
                self.assertEqual(result.returncode, 0, result.stderr)
                flags, line = result.stdout.splitlines()
                self.assertIn(
                    "VLLM_FL_HY4_FINAL=" + str(int(name == "compact915-final")), flags
                )
                args = shlex.split(line)
                self.assertEqual(args[:3], ["vllm", "serve", "missing model"])
                self.assertEqual("--headless" in args, rank == 1)
                self.assertEqual(
                    args[args.index("--tensor-parallel-size") + 1],
                    "16" if name == "eager" else "8",
                )
                if name != "eager":
                    self.assertEqual(
                        args[args.index("--pipeline-parallel-size") + 1], "2"
                    )
                    self.assertEqual(args[args.index("--max-model-len") + 1], "66560")
                    cfg = json.loads(args[args.index("--compilation-config") + 1])
                    expected = [1, 2, 4, 8, 16, 19, 32, 64]
                    if name == "compact915-final":
                        expected.insert(5, 17)
                    self.assertEqual(cfg["cudagraph_capture_sizes"], expected)
                    self.assertEqual(
                        args[args.index("--gpu-memory-utilization") + 1], "0.915"
                    )
                    self.assertEqual(args[args.index("--watermark") + 1], "0.20")

    def test_real_cli_handoff_without_hardware(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "config.json").write_text("{}")
            stub = root / "vllm"
            stub.write_text(
                '#!/bin/sh\nprintf "%s\\n" "$VLLM_FL_HY4_FINAL" "$VLLM_PP_LAYER_PARTITION" "$@"\n'
            )
            stub.chmod(0o700)
            result = self.launch(
                "compact915-final",
                1,
                MODEL_DIR=folder,
                PATH=folder + os.pathsep + os.environ["PATH"],
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            lines = result.stdout.splitlines()
            self.assertEqual(lines[:4], ["1", "39,39", "serve", folder])
            self.assertIn("--headless", lines)

    def test_invalid_launch_input(self):
        for profile, rank, flag in (
            ("compact915-final", 2, "--dry-run"),
            ("typo", 1, "--dry-run"),
            ("compact915", 0, "--unknown"),
        ):
            self.assertEqual(self.launch(profile, rank, flag).returncode, 2)


if __name__ == "__main__":
    unittest.main()
