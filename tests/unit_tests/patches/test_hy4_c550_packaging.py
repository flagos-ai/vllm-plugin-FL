# SPDX-License-Identifier: Apache-2.0
"""No network, accelerators or runtime imports required."""

import csv
import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[3] / "examples/hy4_c550"
REVIEW = runpy.run_path(str(EXAMPLE / "review.py"))


class TestPackaging(unittest.TestCase):
    def test_host_command_contains_no_extra_input_mounts(self):
        for rank in range(2):
            cmd = subprocess.check_output(
                ["bash", str(EXAMPLE / "container.sh"), "--dry-run"],
                text=True,
                env=dict(
                    PATH=os.environ["PATH"],
                    NODE_RANK=str(rank),
                    NODE_IP=f"192.0.2.{rank + 1}",
                    MASTER_ADDR="192.0.2.1",
                    SOCKET_IFNAME="test0",
                    ROCE_HCA="rdma0",
                    MODEL_PATH="/weights",
                ),
            )
            self.assertIn(f"NODE_RANK={rank}", cmd)
            self.assertEqual(cmd.count(" -v "), 1)
            self.assertIn("/weights:/model:ro", cmd)
            self.assertNotIn("/pr/", cmd)

    def test_client_plan_is_offline(self):
        plan = subprocess.check_output(
            ["bash", str(EXAMPLE / "client.sh"), "plan"],
            env=dict(PATH=os.environ["PATH"], PORT="18058"),
            text=True,
        )
        calls = json.loads(plan)
        self.assertEqual(
            [int(a[a.index("--random-input-len") + 1]) for a in calls],
            [1024, 1024, 4096, 4096, 16384, 16384, 65536, 65536],
        )
        for args in calls:
            self.assertEqual(
                args[args.index("--base-url") + 1], "http://127.0.0.1:18058"
            )
            self.assertEqual(args[args.index("--max-concurrency") + 1], "64")
            self.assertEqual(args[args.index("--num-prompts") + 1], "128")

    def test_selected_lengths_keep_original_benchmark_commands(self):
        with tempfile.TemporaryDirectory() as work:
            args = [
                sys.executable,
                str(EXAMPLE / "benchmark.py"),
                "--output",
                work,
                "--dry-run",
            ]
            full = json.loads(subprocess.check_output(args))
            partial = args + ["--lengths", "1024", "4096"]
            self.assertEqual(json.loads(subprocess.check_output(partial)), full[:4])
            for bad in ("1024", "5"):
                result = subprocess.run(partial + [bad], capture_output=True)
                self.assertEqual(result.returncode, 2)
            self.assertFalse(list(Path(work).iterdir()))

    def test_checklist_needs_a_complete_independent_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "review.csv"
            REVIEW["new"](dest)
            with self.assertRaises(FileExistsError):
                REVIEW["new"](dest)
            with self.assertRaises(ValueError):
                REVIEW["check"](dest)
            with dest.open(encoding="utf-8-sig", newline="") as f:
                header, *rows = csv.reader(f)
            self.assertEqual(len(rows), 65)
            self.assertEqual(len({r[1] for r in rows}), 65)

            def save():
                with dest.open("w", newline="", encoding="utf-8-sig") as f:
                    csv.writer(f).writerows([header, *rows])

            for n, row in enumerate(rows):
                row[2:] = ["hit" if n < 52 else "mixed", f"fixture-{n}"]
            save()
            self.assertTrue(REVIEW["check"](dest)["meets_threshold"])
            rows[0][2] = "unknown"
            save()
            self.assertFalse(REVIEW["check"](dest)["meets_threshold"])
            rows[0] = rows[1]
            save()
            with self.assertRaises(ValueError):
                REVIEW["check"](dest)

    def test_corrupt_sources_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in (
                "src.tgz",
                "json.hpp",
                "operators.tgz",
                "hy4_final_topk.py",
                "hy4_final_prefill.py",
            ):
                (Path(tmp) / name).write_text("invalid")
            proc = subprocess.run(
                ["bash", str(EXAMPLE / "sources.sh"), "check", tmp],
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
