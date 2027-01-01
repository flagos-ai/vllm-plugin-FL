# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Small CPU-only traces attest the matching rules, not model coverage."""

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

APP = Path(__file__).resolve().parents[3] / "examples/cosyvoice3_r11"
with patch.object(sys, "path", [str(APP), *sys.path]):
    import attribution
    import capture
    import compare


def write(path, obj):
    path.write_text(json.dumps(obj))


def event(name, cat, start, duration, corr=None, tid=7):
    return dict(
        ph="X",
        cat=cat,
        name=name,
        pid=7,
        tid=tid,
        ts=start,
        dur=duration,
        args={"correlation": corr},
    )


def trace(kernel, op="aten::add"):
    return {
        "traceEvents": [
            event("cv3_complete_request_window", "user_annotation", 1, 10),
            event(op, "cpu_op", 2, 5),
            event("mcLaunchKernel", "cuda_runtime", 3, 1, 5),
            event(kernel, "kernel", 6, 1, 5),
            event("mcLaunchKernel", "cuda_runtime", 12, 1, 8),
            event("unrelated", "kernel", 13, 1, 8),
        ]
    }


def mock_run(folder, side):
    native = side == "native"
    root = folder / side
    profile = root / "profile"
    profile.mkdir(parents=True)
    for phase in ("warmup", "measured"):
        write(
            root / f"{phase}.json",
            dict(
                phase=phase,
                profile=side,
                status="completed",
                capture_only=True,
                seedtts_en_verified=True,
                low_std=0,
                completed=16,
                max_api_overlap=16,
                concurrency=16,
                ids=list(range(16)),
                cleanup={"queues": 0},
            ),
        )
    t = profile / compare.TRACE
    write(t, trace("native_add" if native else "opt_add"))
    digest = "a" * 64
    if not native:
        write(
            profile / "loads.jsonl",
            dict(
                kernel="opt_add",
                flagtree_record_match=True,
                loader_sha256=digest,
                compiler_sha256=digest,
                binary_sha256=digest,
                source_sha256=digest,
            ),
        )
    meta = dict(
        side=side,
        pid=7,
        rank=0,
        seed=20261110,
        flow_steps=5,
        requests=16,
        warmup=16,
        concurrency=16,
        worker="vllm.v1.worker.gpu_worker.Worker" if native else "vllm_fl.worker",
        sha256=capture.file_sha(t),
        source=capture.source_receipt(),
        checkpoint={"test": digest},
        graph="FULL_AND_PIECEWISE",
        versions=dict(
            torch="test",
            torchaudio="test",
            transformers="test",
            vllm="0.28.0" if native else "0.28.0+empty",
        ),
        manifest="7cd29f701743e6c7033edbca764ddc0b979de8c4f4907eff5e5454682114661f",
        registrations={}
        if native
        else {
            "cv3.dispatch.aten::add#" + digest[:16]: dict(
                schema="add", module="test", source_sha256=digest
            )
        },
        loads_sha256=None if native else capture.file_sha(profile / "loads.jsonl"),
    )
    write(profile / "receipt.json", meta)


class TestPair(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.parent = Path(self.temp.name)
        capture.file_sha.cache_clear()
        for side in ("native", "r11"):
            mock_run(self.parent, side)

    def test_reviews_are_bound_to_both_captures(self):
        body = compare.build(self.parent)
        items = json.loads(body)["functions"]
        digest = hashlib.sha256(body).hexdigest()
        review = self.parent / "decisions.csv"

        def save(hit):
            with review.open("w", newline="") as f:
                out = csv.writer(f)
                out.writerow(compare.HEADER)
                for i, name in enumerate(capture.OPERATORS, 1):
                    out.writerow(
                        (i, name, digest, "hit" if i == hit else "unknown", "unit test")
                    )

        save(5)
        result = compare.check(items, digest, review)
        self.assertEqual(result["reviewed_hits"], [5])
        self.assertFalse(result["passed"])
        with self.assertRaises(ValueError):
            compare.check(items, "wrong", review)
        save(4)
        with self.assertRaisesRegex(ValueError, "Missing paired"):
            compare.check(items, digest, review)

    def test_graph_roles_use_each_sides_own_steps(self):
        roles = [dict(id=40, native=[dict(calls=8)], r11=[dict(calls=9)])]
        item = dict(
            id=17, native=[dict(calls=192)], r11=[dict(calls=216, load_lines=[7])]
        )
        compare.validate_hit(item, roles)
        item["native"][0]["calls"] += 1
        with self.assertRaisesRegex(ValueError, "graph role"):
            compare.validate_hit(item, roles)
        item["id"] = 39
        with self.assertRaisesRegex(ValueError, "sampling-write"):
            compare.validate_hit(item, roles)

    def test_checked_native_worker_and_plugin_exclusion(self):
        import os
        from types import SimpleNamespace as Obj

        native = capture.Capture.__new__(capture.Capture)
        native.side = "native"
        config = Obj(
            parallel_config=Obj(
                worker_cls="vllm.v1.worker.gpu_worker.Worker",
                pipeline_parallel_size=1,
                tensor_parallel_size=1,
                data_parallel_size=1,
            ),
            model_config=Obj(enforce_eager=False, dtype="torch.bfloat16"),
            compilation_config=Obj(cudagraph_mode="FULL_AND_PIECEWISE"),
        )
        model = Obj(model=Obj(fp16=True, llm=Obj(vllm=Obj(vllm_config=config))))
        with (
            patch.dict(os.environ, VLLM_ENABLE_V1_MULTIPROCESSING="0"),
            patch.dict(sys.modules, {}, clear=True),
        ):
            self.assertEqual(
                native.check_worker(model), config.parallel_config.worker_cls
            )
            sys.modules["flag_gems"] = Obj()
            with self.assertRaisesRegex(ValueError, "vendor worker"):
                native.check_worker(model)

    def test_invalid_receipts_rejected(self):
        receipt = self.parent / "native/profile/receipt.json"
        original = compare.read(receipt)
        for key, value in (
            ("worker", "vllm_fl"),
            ("flow_steps", 10),
            ("checkpoint", {}),
            ("sha256", "incorrect"),
            ("side", "r11"),
            ("source", {}),
        ):
            with self.subTest(key=key):
                write(receipt, dict(original, **{key: value}))
                with self.assertRaises(ValueError):
                    compare.build(self.parent)

    def test_no_credit_for_unverified_or_ambiguous_jit(self):
        p = self.parent / "r11/profile/loads.jsonl"
        row = compare.read(p)
        self.assertIn("opt_add", attribution.providers([row]))
        self.assertFalse(
            attribution.providers([row, dict(row, flagtree_record_match=False)])
        )
        self.assertFalse(
            attribution.providers([row, dict(row, compiler_sha256="b" * 64)])
        )
        self.assertFalse(
            attribution.providers([row, {"kernel": "opt_add", "unresolved": "missing"}])
        )

    def test_wrong_thread_and_truncated_trace(self):
        p = self.parent / "trace.json"
        data = trace("opt_add")
        data["traceEvents"][1]["tid"] = 99
        write(p, data)
        self.assertFalse(attribution.collect(p, {"side": "native", "pid": 7}, []))
        p.write_text('{"traceEvents":[')
        with self.assertRaisesRegex(ValueError, "truncated"):
            list(attribution.events(p))

    def test_no_credit_from_fusion_name_or_altered_source(self):
        p = self.parent / "trace.json"
        write(p, trace("cv3_flow_rotary_qk", "other"))
        meta = compare.read(self.parent / "r11/profile/receipt.json")
        row = compare.read(self.parent / "r11/profile/loads.jsonl")
        row["kernel"] = "cv3_flow_rotary_qk"
        found = attribution.collect(p, meta, [row])
        self.assertEqual(set(found), {14, 18, 23})
        self.assertFalse(found[14][0]["load_lines"])
        row["source_sha256"] = meta["source"]["vllm_fl/models/cosyvoice3/r11/rotary.py"]
        found = attribution.collect(p, meta, [row])
        self.assertEqual(found[14][0]["load_lines"], [1])


if __name__ == "__main__":
    unittest.main()
