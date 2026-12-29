# SPDX-License-Identifier: Apache-2.0

import runpy
import tempfile
import unittest
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "hy4_c550"
TOOLS = runpy.run_path(str(EXAMPLE / "prepare_topk.py"))
SAMPLE = b"""
def non_tle_top_k_per_row_decode(NUM_ROWS: tl.constexpr):
    return tl.program_id(0)
non_tle_top_k_per_row_decode[(num_rows,)](NUM_ROWS=num_rows,)
"""


class TestTopKBuild(unittest.TestCase):
    def test_keep_real_launch_rows(self):
        for stage in ("decode", "prefill"):
            source = SAMPLE.replace(b"decode", stage.encode())
            data = TOOLS["stabilize"](stage, source)
            self.assertIn(b"[(num_rows,)](NUM_ROWS=0,)", data)
            with self.assertRaises(ValueError):
                TOOLS["stabilize"](stage, data)

    def test_reject_kernel_using_rows(self):
        with self.assertRaisesRegex(ValueError, "now uses"):
            TOOLS["stabilize"](
                "decode", SAMPLE.replace(b"tl.program_id(0)", b"NUM_ROWS")
            )

    def test_verify_both_digests(self):
        for original, prepared in TOOLS["PINS"].values():
            self.assertIn(original, (EXAMPLE / "sources.sh").read_text())
            self.assertIn(prepared, (EXAMPLE / "check.py").read_text())
        with tempfile.TemporaryDirectory() as folder:
            src, dst = Path(folder) / "input", Path(folder) / "output"
            src.write_bytes(SAMPLE)
            with self.assertRaisesRegex(ValueError, "source"):
                TOOLS["prepare"]("decode", src, dst)
            self.assertFalse(dst.exists())
