# SPDX-License-Identifier: Apache-2.0
"""Network-free checks for the audio replay clients."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[3] / "examples/whisper_c550"
bench = runpy.run_path(str(EXAMPLE / "benchmark.py"))
trace = runpy.run_path(str(EXAMPLE / "capture.py"))


class TestReplay(unittest.TestCase):
    def test_frozen_load(self):
        argv = bench["build"](
            Path("weights"), "http://localhost:8000", Path("artifacts"), 2
        )
        for flag, expected in {
            "--num-warmups": "128",
            "--num-prompts": "2620",
            "--max-concurrency": "128",
            "--result-filename": "c128_round2.json",
            "--custom-output-len": "440",
        }.items():
            self.assertEqual(argv[argv.index(flag) + 1], expected)
        self.assertIn("--disable-shuffle", argv)

    def test_round_coverage(self):
        row = dict.fromkeys(bench["KEYS"], 1.0)
        row.update(
            completed=2620,
            failed=0,
            errors=[],
            generated_texts=["foo"] * 2620,
            output_lens=[12] * 2620,
            duration=100.0,
        )
        self.assertAlmostEqual(bench["validate"](row)["RTFx"], 194.52480625)
        row["output_lens"][-1] = 440
        with self.assertRaises(ValueError):
            bench["validate"](row)

    def test_require_closed_event_stream(self):
        event = {
            "choices": [{"delta": {"content": "abc"}}],
            "usage": {"total_tokens": 7},
        }
        with tempfile.TemporaryDirectory() as tmp:
            sse = Path(tmp) / "transcript.sse"
            sse.write_text("data: " + json.dumps(event) + "\n")
            with self.assertRaises(ValueError):
                trace["parse"](sse)
            sse.write_text(sse.read_text() + "data: [DONE]\n")
            self.assertEqual(trace["parse"](sse)["text"], "abc")


if __name__ == "__main__":
    unittest.main()
