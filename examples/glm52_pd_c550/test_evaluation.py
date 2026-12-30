# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the private hand-off between FlagEval and the host client."""

import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import generate
import score


class EvaluationFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for module in (score, generate):
            handle = patch.object(module, "ROOT", self.root)
            handle.start()
            self.addCleanup(handle.stop)
        self.task = "test"
        self.path = self.root / "requests" / self.task / "doc-000.json"
        self.path.parent.mkdir(parents=True, mode=0o700)
        self.job = {"test": 1}
        self.digest = score.signature({0: score.signature(self.job)})

    def test_private_and_idempotent(self):
        score.pin(self.path, self.job)
        score.pin(self.path, self.job)
        with self.assertRaisesRegex(ValueError, "existing artifact differs"):
            score.pin(self.path, {"test": 2})
        self.assertEqual(score.read(self.path), self.job)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_handoff_failure_cleans_up(self):
        owner = type("Owner", (), {"st_uid": 1100, "st_gid": 1200})()
        with (
            patch.object(os, "geteuid", return_value=0),
            patch.object(score, "ROOT") as root,
            patch.object(os, "fchown", side_effect=PermissionError) as chown,
        ):
            root.stat.return_value = owner
            with self.assertRaises(PermissionError):
                score.pin(self.path, self.job)
            self.assertEqual(chown.call_args.args[1:], (1100, 1200))
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_host_checks_files_without_network(self):
        with (
            patch.object(generate, "TASKS", {self.task: (1, (), 0)}),
            patch.object(generate, "EXPECTED_PAYLOADS", {self.task: self.digest}),
            patch.object(generate, "fetch", side_effect=AssertionError),
        ):
            with self.assertRaises(FileNotFoundError):
                generate.load_requests()
            score.pin(self.path, self.job)
            self.assertEqual(generate.load_requests(), {(self.task, 0): self.job})
            self.path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "unexpected FlagEval"):
                generate.load_requests()


if __name__ == "__main__":
    unittest.main()
