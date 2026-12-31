# SPDX-License-Identifier: Apache-2.0
"""Synthetic review records only. No profiler run or device is required."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import review_coverage as review


class TestReview(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "proof").mkdir()
        (self.root / "proof" / "one").write_text("fixture")
        self.entries = {}
        self.notes = []

    def add(self, name, arm="native", role="P", owner=None):
        key = str(len(self.entries))
        row = dict.fromkeys(review.GROUP, "fixture")
        row.update(id=key, arm=arm, role=role)
        self.entries[key] = row
        self.notes.append(
            dict(
                row,
                type="custom",
                identity=name,
                basis="test",
                implementation=owner or ("native" if arm == "native" else "FlagTree"),
                proof="one",
            )
        )

    def result(self):
        return review.reconcile(self.root, self.entries, self.notes, {})

    def test_denominator_and_exact_threshold(self):
        for i in range(55):
            self.add(str(i))
            if i < 44:
                self.add(str(i), "flagos")
        self.add("0", role="D")
        self.add("0", "flagos", "D")
        data = self.result()
        self.assertEqual(
            (data["numerator"], data["denominator"], data["required"]), (44, 55, 44)
        )
        self.assertTrue(data["meets_threshold"])
        self.add("1", "flagos", owner="fallback")
        result = self.result()
        self.assertFalse(result["meets_threshold"])
        self.assertEqual(result["numerator"], 43)
        self.assertEqual(result["operators"][1]["status"], "mixed")

    def test_require_both_stages(self):
        self.add("x")
        self.add("x", role="D")
        self.add("x", "flagos")
        self.assertEqual(self.result()["operators"][0]["missing_roles"], ["D"])

    def test_fusion(self):
        self.add("a")
        self.add("b")
        self.add("a", "flagos")
        self.notes.append(dict(self.notes[-1], identity="b", basis="second function"))
        answer = self.result()
        self.assertEqual(len(answer["fusions"]), 1)
        self.assertEqual(answer["numerator"], 2)
        self.notes[-1]["identity"] = "absent"
        with self.assertRaises(ValueError):
            self.result()

    def test_unknown_prevents_score(self):
        self.add("x")
        self.add("x", "flagos")
        self.add("-", "flagos", owner="unknown")
        data = self.result()
        self.assertEqual(data["status"], "pending")
        self.assertNotIn("fraction", data)
        self.assertNotIn("meets_threshold", data)
        self.notes[-1]["implementation"] = "extra"
        self.assertEqual(self.result()["numerator"], 1)
        self.notes[-1]["identity"] = "x"
        with self.assertRaises(ValueError):
            self.result()

    def test_no_evidence_and_edited_group(self):
        self.add("x")
        original = self.notes[0]
        for change in (
            {"basis": ""},
            {"proof": "missing"},
            {"proof": "../one"},
            {"operator_name": "modified"},
            {"kernel_call_count": "0"},
            {"implementation": "FlagCX"},
            {"identity": ""},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.notes = [dict(original, **change)]
                self.result()
        for notes in ([], [original, original]):
            self.notes = notes
            with self.assertRaises(ValueError):
                self.result()

    def test_mismatched_precision_and_admission(self):
        dest = self.root / "native"
        dest.mkdir()
        for key, invalid in (
            ("indexer", "BF16"),
            ("decode_admission", 25),
            ("tp", [8, 8]),
            ("concurrency", 32),
            ("ignore_eos", 1),
        ):
            (dest / "deployment.json").write_text(
                json.dumps({**review.COMMON, key: invalid})
            )
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                review.check_pair(self.root, {})

    def test_worker_groups(self):
        manifest = {"traces": {"P": "a", "D": "b"}}
        for role in ("p0", "p1", "d0", "d1"):
            folder = self.root / role
            folder.mkdir()
            first = int(role[1]) * 8
            trace = None if first else {"sha256": manifest["traces"][role[0].upper()]}
            workers = [
                dict(
                    rank=i,
                    pid=i + 1,
                    started_at=1,
                    stopped_at=2,
                    plugins=",".join(review.PLUGINS),
                    versions=review.PACKAGES,
                    kv_connector="MooncakeConnector",
                    indexer_kv_dtype="fp8",
                    indexer_cache_count=1,
                    moe_alignment=review.ALIGNMENT,
                    forbidden=[],
                    libs=[],
                    capture=i == 0,
                )
                for i in range(first, first + 8)
            ]
            data = dict(
                role=role,
                profile="short",
                operator_sha256=review.OP_SHA256,
                workers=workers,
                trace=trace,
            )
            (folder / "summary.json").write_text(json.dumps(data))
        self.assertEqual(len(review.check_workers(self.root, manifest, False)), 4)
        data["workers"][-1]["indexer_kv_dtype"] = "bf16"
        (folder / "summary.json").write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            review.check_workers(self.root, manifest, False)

    def test_trace_reuse(self):
        with (
            patch.object(
                review,
                "groups",
                side_effect=lambda root, arm, role: [dict(id=arm + role, trace=role)],
            ),
            self.assertRaises(ValueError),
        ):
            review.inventory(self.root, review.ARMS)


if __name__ == "__main__":
    unittest.main()
