# SPDX-License-Identifier: Apache-2.0
"""Offline tests for extract_trace.py. No runtime, model or GPU needed."""

import csv
import gzip
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import extract_trace as et


def kernel(**kwargs):
    return {"cat": "kernel", "name": "sym<int, float>", "dur": 0.129, "args": kwargs}


def api(name, eid):
    return {"cat": "cpu_op", "name": name, "args": {"External id": eid}}


class TraceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "dp0_rank0.pt.trace.json"
        self.out = self.root / "out"

    def write(self, events):
        self.path.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

    def evidence(self):
        with gzip.open(
            self.out / "evidence.csv.gz", "rt", encoding="utf-8", newline=""
        ) as stream:
            return list(csv.DictReader(stream))

    def test_cpu_join_after_kernel_with_mixed_contexts(self):
        large = 2**65
        self.write(
            [
                kernel(external_id=large),
                kernel(external_id=str(large)),
                kernel(external_id=1),
                kernel(external_id=2),
                kernel(external_id=3),
                kernel(),
                kernel(external_id=-1),
                kernel(external_id=0),
                api("aten::op_a", str(large)),
                api("aten::op_a", large),
                api("aten::op_b", 1),
                api("aten::op_c", "1"),
                api("aten::op_d", 2),
                {"cat": "gpu_memcpy", "dur": 762},
            ]
        )
        report = et.extract(self.path, "P", self.out)
        self.assertEqual(report["kernels"], 8)
        self.assertEqual(report["kernel_time_us"], "1.032")
        self.assertEqual(report["multi_context_symbols"], 1)
        self.assertEqual(
            report["attribution_calls"],
            dict(direct=3, missing=3, ambiguous=1, unmatched=1),
        )
        rows = {r["external_id"]: r for r in self.evidence()}
        self.assertEqual(rows[str(large)]["operator_name"], "aten::op_a")
        self.assertEqual(rows[str(large)]["kernel_call_count"], "2")
        self.assertEqual(rows["1"]["operator_name"], "")
        self.assertEqual(
            json.loads(rows["1"]["cpu_candidates"]), ["aten::op_b", "aten::op_c"]
        )
        self.assertEqual(rows["2"]["operator_name"], "aten::op_d")
        with self.assertRaises(FileExistsError):
            et.extract(self.path, "P", self.out)

    def test_graph_formats(self):
        backends = (
            "mcGraphLaunch",
            "cudaGraphLaunch_ptsz",
            "hipGraphLaunch",
            "cuGraphLaunch",
        )
        events = [
            api("outer", 7),
            kernel(external_id=7, graphId=22, graphNodeId=90),
            kernel(**{"graph id": 1, "graph node id": 23}),
        ]
        for i, name in enumerate(backends, 1):
            events.extend(
                [
                    kernel(correlation=i, external_id=7),
                    {
                        "cat": "cuda_driver",
                        "name": name,
                        "args": {"correlation": str(i), "External id": 7},
                    },
                ]
            )
        self.write(events)
        report = et.extract(self.path, "D", self.out, require_graph=True)
        self.assertEqual(report["kernels_correlated_to_replay"], 4)
        self.assertEqual(report["graph_launch_ids_with_kernels"], 4)
        self.assertEqual(report["kernels_with_graph_ids"], 2)
        self.assertEqual(report["attribution_calls"], {"graph": 6})
        rows = self.evidence()
        self.assertEqual({r["operator_name"] for r in rows}, {""})
        self.assertEqual({r["graph_node_id"] for r in rows}, {"", "23", "90"})
        links = [json.loads(r["graph_launches"])[0] for r in rows if r["correlation"]]
        self.assertEqual({x["api"] for x in links}, set(backends))
        self.assertEqual({x["external_id"] for x in links}, {"7"})

    def test_cli_gzip_digests(self):
        src = self.path.with_suffix(".json.gz")
        raw = json.dumps([kernel()]).encode()
        src.write_bytes(gzip.compress(raw))
        cmd = [
            sys.executable,
            "-B",
            et.__file__,
            "--role",
            "P",
            "--trace",
            src,
            "--out",
            self.out,
        ]
        report = json.loads(subprocess.check_output(cmd))
        self.assertEqual(report, json.loads((self.out / "summary.json").read_bytes()))
        self.assertEqual(report["expanded_sha256"], hashlib.sha256(raw).hexdigest())
        for path, key in [
            (src, "sha256"),
            (Path(et.__file__), "extractor_sha256"),
            (self.out / "kernel_time.csv", "kernel_time_sha256"),
            (self.out / "evidence.csv.gz", "evidence_sha256"),
        ]:
            self.assertEqual(report[key], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_chunk_boundaries_and_metadata(self):
        name = 'α\n捲積 "A", [}]'
        item = dict(kernel(), name=name)
        data = {"before": {"any": []}, "traceEvents": [item], "end": 123.45e-17}
        self.path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        with patch.object(et, "CHUNK", 5):
            et.extract(self.path, "P", self.out)
        self.assertEqual(self.evidence()[0]["kernel_name"], name)

    def test_invalid_or_truncated(self):
        self.write([kernel()])
        raw = self.path.read_bytes()
        for i, data in enumerate(
            [raw[:-2], raw + b"tail", raw[:-1] + b',"traceEvents":[]}']
        ):
            with self.subTest(i=i):
                self.path.write_bytes(data)
                out = self.root / str(i)
                with self.assertRaises(ValueError):
                    et.extract(self.path, "P", out)
                self.assertFalse((out / "summary.json").exists())
        broken = self.path.with_suffix(".json.gz")
        broken.write_bytes(gzip.compress(raw)[:-3])
        with self.assertRaises((OSError, EOFError)):
            et.extract(broken, "P", self.out)
        self.assertFalse((self.out / "summary.json").exists())

    def test_window_guards(self):
        cases = [
            [],
            [dict(kernel(), dur=None)],
            [dict(kernel(), dur=-1)],
            [kernel(), {"cat": "metadata", "args": {"Dropped events": 1}}],
            [kernel(), {"cat": "cuda_runtime", "name": "mcStreamBeginCapture"}],
        ]
        for index, events in enumerate(cases):
            self.write(events)
            with self.subTest(i=index), self.assertRaises(ValueError):
                et.extract(self.path, "P", self.root / str(index))
        self.write([kernel()])
        for name in (
            "rank10.json",
            "rank01.json",
            "graph_capture_rank0.json",
            "no_rank.json",
        ):
            bad = self.root / name
            bad.write_bytes(self.path.read_bytes())
            with self.subTest(filename=name), self.assertRaises(ValueError):
                et.extract(bad, "P", self.out)

    def test_replay_requires_matching_correlation(self):
        self.write(
            [
                kernel(correlation=1),
                {
                    "cat": "cuda_runtime",
                    "name": "mcGraphLaunch",
                    "args": {"correlation": 2},
                },
            ]
        )
        with self.assertRaisesRegex(ValueError, "correlated"):
            et.extract(self.path, "D", self.out, require_graph=True)
        self.assertFalse((self.out / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
