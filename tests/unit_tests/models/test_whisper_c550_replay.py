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


review = runpy.run_path(str(EXAMPLE / "review.py"))
prepare = runpy.run_path(str(EXAMPLE / "prepare.py"))


class TestReplay(unittest.TestCase):
    def test_review_requires_evidence_for_both_windows(self):
        rows = [
            dict(
                id=i,
                function=op,
                single="hit",
                single_evidence="a",
                eight="hit",
                eight_evidence="b",
            )
            for i, op in review["OPS"].items()
        ]
        self.assertEqual(review["check"](rows)["total"], 37)
        self.assertEqual(review["check"](rows)["excluding_fill"], 36 / 37)
        for row in rows[:8]:
            row["eight"] = "mixed"
        self.assertFalse(review["check"](rows)["passed"])
        rows[0]["eight_evidence"] = ""
        with self.assertRaises(ValueError):
            review["check"](rows)
        with self.assertRaises(ValueError):
            review["check"](rows[1:])

    def test_verify_only_never_downloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                prepare["corpus"](folder, True)
            self.assertEqual(list(folder.iterdir()), [])
            (folder / "test-clean.tar.gz").write_bytes(b"incorrect")
            with self.assertRaises(ValueError):
                prepare["corpus"](folder, False)
            self.assertEqual((folder / "test-clean.tar.gz").read_bytes(), b"incorrect")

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
