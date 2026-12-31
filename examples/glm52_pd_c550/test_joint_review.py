# SPDX-License-Identifier: Apache-2.0
"""Exercise the entire offline review using fake endpoints and synthetic traces."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import extract_trace
import review_coverage as audit
import test_capture_coverage
import test_capture_native


class JointReview(unittest.TestCase):
    def fixtures(self, arm, folder):
        case = (
            test_capture_native.TestMooncake
            if arm == "native"
            else test_capture_coverage.TestWindow
        )()
        case.setUp()
        self.addCleanup(case.doCleanups)
        if arm == "native":
            case.run_pair()
        else:
            case.run_window()
        shutil.copytree(case.out, folder / "coverage")
        for stage in audit.ROLES:
            trace = folder / f"{stage}_rank0.1.pt.trace.json"
            events = [
                dict(cat="cpu_op", name="aten::example", args={"External id": 7}),
                dict(
                    cat="kernel",
                    name=arm + "_" + stage,
                    args={"External id": 7, "correlation": 1},
                    dur=0.008,
                ),
            ]
            if stage == "D":
                events.append(
                    dict(
                        cat="cuda_runtime",
                        name="mcGraphLaunch",
                        args={"correlation": 1},
                    )
                )
            trace.write_text(json.dumps(events))
            summary = extract_trace.extract(trace, stage, folder / stage, stage == "D")
            for host in (0, 1):
                role = stage.lower() + str(host)
                record = folder / role
                record.mkdir()
                workers = []
                for i in range(host * 8, host * 8 + 8):
                    item = dict(
                        rank=i, pid=i + 1, started_at=1, stopped_at=2, capture=i == 0
                    )
                    if arm == "native":
                        item.update(
                            plugins=",".join(audit.PLUGINS),
                            versions=audit.PACKAGES,
                            kv_connector="MooncakeConnector",
                            indexer_kv_dtype="fp8",
                            indexer_cache_count=1,
                            moe_alignment=audit.ALIGNMENT,
                            forbidden=[],
                            libs=[],
                        )
                    else:
                        item.update(plugins="fl", handoffs=130)
                    workers.append(item)
                content = dict(
                    role=role,
                    profile="short",
                    workers=workers,
                    trace=summary if host == 0 else None,
                )
                if arm == "flagos":
                    (record / "cache.json").write_text("[]")
                    (record / "compile.tgz").write_bytes(b"fixture")
                    content.update(
                        requests_per_rank=130,
                        cache=dict(
                            sha256=audit.sha(record / "cache.json"),
                            archive_sha256=audit.sha(record / "compile.tgz"),
                        ),
                    )
                else:
                    content.update(operator_sha256=audit.OP_SHA256)
                (record / "summary.json").write_text(json.dumps(content))

    def test_offline_review(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "proof").mkdir()
        (root / "proof" / "record").write_text("fixture only")
        for arm in audit.ARMS:
            folder = root / arm
            folder.mkdir()
            self.fixtures(arm, folder)
            path = folder / "deployment.json"
            audit.draft(root, arm, path)
            manifest = audit.read(path)
            self.assertFalse(manifest["reviewed"])
            manifest.update(run=arm, proof="record", driver="fixture", reviewed=True)
            path.write_text(json.dumps(manifest))
        outputs = audit.check_pair(root, {})
        self.assertEqual(outputs["native"]["mooncake"]["transactions"], 130)
        entries = audit.inventory(root, audit.ARMS)
        self.assertEqual(len(entries), 4)
        file = root / "review.csv"
        audit.template(entries, file)
        data = list(audit.rows(file))
        for row in data:
            row.update(
                type="aten",
                identity="aten::example",
                basis="synthetic",
                proof="record",
                implementation="native" if row["arm"] == "native" else "FlagGems",
            )
        result = audit.reconcile(root, entries, data, {})
        self.assertEqual(result["denominator"], 1)
        self.assertEqual(result["numerator"], 1)
        proof = root / "flagos" / "D" / "evidence.csv.gz"
        proof.write_bytes(proof.read_bytes() + b"modified")
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            audit.inventory(root, audit.ARMS)


if __name__ == "__main__":
    unittest.main()
