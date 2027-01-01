# SPDX-License-Identifier: Apache-2.0
"""Exercise fixed HY4 capture inputs without weights, vLLM or a running service."""

import importlib.util
import json
import os
import shlex
import subprocess
import tempfile
import unittest
from hashlib import sha256
from itertools import count
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "examples" / "hy4_c550"
SPEC = importlib.util.spec_from_file_location("hy4_capture", EXAMPLE / "capture.py")
CAP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CAP)


class CaptureTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "window"
        self.config = self.root / "trace-settings.json"
        self.config.write_text(
            json.dumps(dict(rank=0, graphs="current", sizes=CAP.GRAPH_SIZES["current"]))
        )
        self.tokens = list(range(4096))
        self.raw = CAP.encode(self.tokens) + b"\n"

    def test_fixed_prompt_two_phases_and_offline_audit(self):
        ids = count()
        routes = []
        expected = CAP.encode(
            dict(
                model="hy4-preview",
                prompt=self.tokens,
                max_tokens=256,
                temperature=0,
                ignore_eos=True,
                seed=0,
            )
        )

        def query(base, route, body):
            routes.append(route)
            if route == "/tokenize":
                self.assertEqual(json.loads(body)["prompt"], CAP.TEXT * 256)
                return CAP.encode(dict(tokens=self.tokens + [99]))
            if route == "/v1/completions":
                self.assertEqual(body, expected)
                return CAP.encode(
                    dict(
                        id=f"cmpl-{next(ids)}",
                        usage=dict(prompt_tokens=4096, completion_tokens=256),
                        choices=[dict(finish_reason="length")],
                    )
                )
            return b""

        with (
            patch.object(CAP, "query", query),
            patch.object(CAP, "PROMPT_SHA", sha256(self.raw).hexdigest()),
        ):
            CAP.capture("local", self.output, self.root)
            batch = ["/v1/completions"] * 64
            self.assertEqual(
                routes, ["/tokenize", *batch, "/start_profile", *batch, "/stop_profile"]
            )
            self.assertEqual(
                (self.output / "prompt_token_ids.json").read_bytes(), self.raw
            )
            (self.output / "measured.json").write_text("[]")
            with self.assertRaises(ValueError):
                CAP.verify(self.output)

    def test_reject_changed_prompt_before_generation(self):
        with patch.object(
            CAP, "query", return_value=CAP.encode(dict(tokens=self.tokens))
        ) as q:
            with self.assertRaisesRegex(ValueError, "4096-token"):
                CAP.capture("local", self.output, self.root)
            self.assertEqual(q.call_count, 1)
            self.assertFalse((self.output / "window.json").exists())

    def test_stop_profiler_on_failed_measurement(self):
        with (
            patch.object(CAP, "query", return_value=b'{"tokens":[]}') as q,
            patch.object(CAP, "prompt_bytes", return_value=self.raw),
            patch.object(CAP, "batch", side_effect=[[], RuntimeError("failure")]),
        ):
            with self.assertRaises(RuntimeError):
                CAP.capture("local", self.output, self.root)
            self.assertEqual(q.call_args.args[1], "/stop_profile")
            self.assertFalse((self.output / "window.json").exists())

    def test_graph_selection_is_trace_only(self):
        def launch(rank, **extra):
            env = dict(
                PATH=os.environ["PATH"],
                MODEL_DIR="/model",
                NODE_RANK=str(rank),
                NODE_IP=f"192.0.2.{rank + 1}",
                MASTER_ADDR="192.0.2.1",
                **extra,
            )
            return subprocess.run(
                ["bash", str(EXAMPLE / "launch.sh"), "--dry-run"],
                env=env,
                text=True,
                capture_output=True,
            )

        for rank in (0, 1):
            for mode in (None, "current", "reference"):
                options = {}
                if mode is not None:
                    options.update(HY4_TRACE_DIR=str(self.root), HY4_TRACE_GRAPHS=mode)
                run = launch(rank, **options)
                self.assertEqual(run.returncode, 0, run.stderr)
                args = shlex.split(run.stdout)
                sizes = json.loads(args[args.index("--compilation-config") + 1])[
                    "cudagraph_capture_sizes"
                ]
                self.assertEqual(sizes, CAP.GRAPH_SIZES[mode or "current"])
                self.assertIn("VLLM_FL_HY4_FINAL=1", args)
                self.assertEqual("--profiler-config" in args, mode is not None)
                self.assertEqual(
                    args[args.index("--gpu-memory-utilization") + 1], "0.915"
                )
        self.assertNotEqual(launch(0, HY4_TRACE_GRAPHS="reference").returncode, 0)
        self.assertNotEqual(
            launch(0, HY4_TRACE_DIR=str(self.root), HY4_TRACE_GRAPHS="bad").returncode,
            0,
        )


if __name__ == "__main__":
    unittest.main()
