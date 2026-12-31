# SPDX-License-Identifier: Apache-2.0
"""Test worker logs, graph evidence and cache joins offline."""

import io
import json
import shlex
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import launch
import readiness
import worker_evidence as w

HOSTS = dict(p0="192.0.2.1", p1="192.0.2.2", d0="192.0.2.3", d1="192.0.2.4")


class TestEvidence(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.log = self.root / "logs"
        self.profile = self.log / "profile"
        self.profile.mkdir(parents=True)
        self.output = self.log / "worker-evidence"
        self.archive = self.root / "extract"
        self.archive.mkdir()
        self.csv = self.archive / "kernel_time.csv"
        self.out = self.root / "link.json"
        self.cache = self.root / "triton"
        self.cache.mkdir()
        self.trace = self.profile / "dp0_pp0_tp0_dcp0_ep0_rank0.123.pt.trace.json"
        for name in ("worker/worker.py", "compilation/graph.py"):
            path = self.root / "lib/vllm_fl" / name
            path.parent.mkdir(parents=True)
            path.write_text("# test")
        for module, attr, val in [
            (launch, "LOG", self.log),
            (readiness, "LOG", self.log),
            (launch, "ROOT", self.root),
        ]:
            ctx = patch.object(module, attr, val)
            ctx.start()
            self.addCleanup(ctx.stop)

    def logs(self, role):
        text = [
            shlex.join(launch.worker_args(role, "short", HOSTS)),
            "GPU KV cache size: 164,096 tokens",
        ]
        if role[1] == "0":
            self.trace.write_text("test")
        for local in range(8):
            rank = int(role[1]) * 8 + local
            pid = 600 + local
            prefix = f"(Worker_TP{rank} pid={pid}) "
            text.append(f"GLM52_SAMPLING_CHECK rank={rank} native_exponential=True")
            text.append(prefix + f"GLM52_KV_MATCH {rank} 6336 379404288")
            text.append(
                prefix
                + "[GLM52] _C_cache_ops::concat_mla_q -> glm52_concat_mla_q_kernel"
            )
            if role[0] == "d":
                text.append(
                    prefix
                    + f"GLM52_GPU_TAKEOVER pid={pid} pair_add=Gems diff_out=Gems schedule=True"
                )
                for n in (14, 32):
                    text.append(
                        prefix + f"GLM52 native routed W2 ran rank={rank} batch={n}"
                    )
            status = "SENT" if role[0] == "p" else "OK"
            text.extend(
                [
                    prefix
                    + f"GLM52_KV_CHECK {status} rank={rank} pages=6336 bytes=379404288 count=1"
                ]
                * 130
            )
            with (self.log / f"worker-{rank}.jsonl").open("x") as stream:
                for start in (True, False):
                    print(
                        json.dumps(
                            dict(
                                rank=rank,
                                plugins="fl",
                                start=start,
                                capture=rank == 0,
                                model=w.GRAPH_MODEL,
                                time=1 if start else 2,
                            )
                        ),
                        file=stream,
                    )
        content = "\n".join(text)
        (self.log / (role + ".log")).write_text(content)
        return content

    def collect(self, role):
        self.logs(role)
        (self.cache / "abc.ttir").write_text(
            'tt.func public @fused_k(%x: i32)\n#loc = loc("ops.py":12:7)'
        )
        (self.cache / "abc.ttgir").write_text("tt.func public @ignored")
        (self.cache / "other.ttir").write_text("tt.func public @fused_k")
        (self.cache / "secret.json").write_text("{}")
        (self.cache / "not_source.ttir").symlink_to(self.cache / "secret.json")
        with (
            patch.object(launch, "deployment", return_value=(role, "short", HOSTS)),
            patch.object(w, "cache_roots", return_value={"triton": self.cache}),
            redirect_stdout(io.StringIO()),
        ):
            w.collect()
        return json.loads((self.output / "summary.json").read_text())

    def test_collect(self):
        report = self.collect("d0")
        self.assertEqual([r["rank"] for r in report["workers"]], list(range(8)))
        self.assertEqual(
            [r["capture"] for r in report["workers"]], [True] + 7 * [False]
        )
        self.assertEqual(report["cache"]["entries"], 2)
        self.assertEqual(report["trace"]["sha256"], w.sha(self.trace))
        for r in report["workers"]:
            self.assertTrue(
                r["concat_registration_logged"] and r["decode_takeover_logged"]
            )
            self.assertEqual(r["native_w2_rows"], [14, 32])
        self.assertEqual(
            json.loads((self.output / "cache.json").read_text())[0]["locations"],
            ["ops.py:12"],
        )

    def test_headless(self):
        report = self.collect("p1")
        self.assertEqual(report["cache"]["entries"], 0)
        self.assertIsNone(report["trace"])
        self.assertEqual([r["rank"] for r in report["workers"]], list(range(8, 16)))
        self.trace.touch()
        with self.assertRaises(RuntimeError):
            w.trace_info("p1", self.log)

    def test_bad_workers(self):
        text = self.logs("p0")
        for old, new in (
            ("pid=600) GLM52_KV_CHECK", "pid=333) GLM52_KV_CHECK"),
            ("pages=6336", "pages=15"),
            ("SENT rank=0", "SENT rank=2"),
            ("GLM52_KV_CHECK SENT", "GLM52_KV_CHECK FAIL"),
            ("bytes=379404288", "bytes=0"),
            ("pid=600", "pid=601"),
        ):
            with self.subTest(old=old, new=new), self.assertRaises(RuntimeError):
                w.workers(
                    "p0",
                    self.log,
                    text.replace(old, new, 1 if old != "pid=600" else -1),
                )
        path = self.log / "worker-0.jsonl"
        path.write_text(path.read_text().replace('"capture": true', '"capture": false'))
        with self.assertRaises(RuntimeError):
            w.workers("p0", self.log, text)

    def test_reject_wrong_profile(self):
        with (
            patch.object(launch, "deployment", return_value=("p0", "mid", HOSTS)),
            self.assertRaises(RuntimeError),
        ):
            w.collect()
        self.assertFalse(self.output.exists())

    def test_multiple_traces(self):
        self.logs("p0")
        (self.profile / "extra.pt.trace.json").touch()
        with self.assertRaises(RuntimeError):
            w.trace_info("p0", self.log)

    def test_inductor(self):
        item = w.source_record(
            "inductor",
            "generated.py",
            b"def triton_xyz(a):\n    pass\ntriton_xyz.run(x)\n",
        )
        self.assertEqual(item["kernels"], ["triton_xyz"])
        self.assertEqual(item["static_call_sites"], {"triton_xyz": 1})

    def extraction(self):
        report = self.collect("d0")
        self.csv.write_text(
            "role,kernel_name,operator_name,attribution,kernel_call_count,kernel_time_us,graph_calls,graph_node_calls\n"
            "D,fused_k,,graph,4,115,4,0\nD,fused_k,aten::dummy,direct,1,2,0,0\nD,other,,missing,2,1,0,0\n"
        )
        evidence = self.archive / "evidence.csv.gz"
        evidence.write_bytes(b"fixture")
        summary = dict(
            report["trace"],
            role="D",
            rank=0,
            kernels=7,
            unique_kernel_names=2,
            reported_event_loss={},
            capture_setup_calls={},
            graph_launch_calls={"mcGraphLaunch": 1},
            kernels_correlated_to_replay=4,
            kernel_time_sha256=w.sha(self.csv),
            evidence_sha256=w.sha(evidence),
            extractor_sha256="4" * 64,
            attribution_calls={"graph": 4, "direct": 1, "missing": 2},
        )
        w.write(self.archive / "summary.json", summary)
        return summary

    def test_link_preserves_ambiguity(self):
        self.extraction()
        with redirect_stdout(io.StringIO()):
            w.link(self.output, self.csv, self.out)
        first, second = json.loads(self.out.read_text())["kernels"]
        self.assertEqual(first["kernel_call_count"], 5)
        self.assertEqual(first["graph_calls"], 4)
        self.assertEqual(len(first["contexts"]), 2)
        self.assertEqual(len(first["source_candidates"]), 2)
        self.assertEqual(second["source_candidates"], [])

    def test_altered_archives(self):
        self.extraction()
        for path in (
            self.csv,
            self.archive / "evidence.csv.gz",
            self.output / "cache.json",
            self.output / "compile.tgz",
        ):
            raw = path.read_bytes()
            path.write_bytes(raw + b"x")
            with self.subTest(path=path), self.assertRaises(RuntimeError):
                w.link(self.output, self.csv, self.out)
            path.write_bytes(raw)

    def test_mixed_trace(self):
        summary = self.extraction()
        for field, bad in (
            ("role", "P"),
            ("sha256", "0" * 64),
            ("kernels", 1),
            ("graph_launch_calls", {}),
            ("reported_event_loss", {"dropped": 1}),
        ):
            (self.archive / "summary.json").write_text(
                json.dumps({**summary, field: bad})
            )
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                w.link(self.output, self.csv, self.out)


if __name__ == "__main__":
    unittest.main()
