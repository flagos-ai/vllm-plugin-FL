# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
import runpy
import unittest
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

# Load the dependency-free policy and driver without initializing any platform.
ROOT = Path(__file__).resolve().parents[3] / "vllm_fl/models/cosyvoice3"
policy = runpy.run_path(str(ROOT / "policy.py"))
drive = runpy.run_path(str(ROOT / "driver.py"))["drive"]


class TestSpeech(unittest.TestCase):
    def test_onset(self):
        blocked = policy["blocked"]
        self.assertFalse(blocked([0] * 9, 18))
        self.assertFalse(blocked([0] * 24, 200))
        self.assertEqual(len(blocked([0] * 25, 200)), 256)
        self.assertFalse(blocked([0] * 22 + [6560] * 3, 200))
        self.assertFalse(blocked([0] * 34 + [6560], 200))
        self.assertFalse(blocked([0] * 50, 200))
        self.assertFalse(blocked([0] * 49, 500))

    def test_cancel_and_stop(self):
        cancelled = []
        for token in [10, 6561]:
            engine = SimpleNamespace(
                add_request=lambda *a: None,
                abort_request=cancelled.append,
                step=lambda token=token: [
                    SimpleNamespace(
                        request_id="r", outputs=[SimpleNamespace(token_ids=[token])]
                    )
                ],
            )
            owner = SimpleNamespace(vllm=engine, vllm_output_queue={}, lock=Lock())
            it = drive(owner, "r", {}, None, 3, {6561})
            self.assertEqual(next(it, None), 10 if token == 10 else None)
            it.close()
            self.assertEqual(owner.vllm_output_queue, {})
        self.assertEqual(cancelled, ["r"])


if __name__ == "__main__":
    unittest.main()
