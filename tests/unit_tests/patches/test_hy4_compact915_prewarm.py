# SPDX-License-Identifier: Apache-2.0

import runpy
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

SOURCE = Path(__file__).resolve().parents[3] / "vllm_fl/models/hy4/c550/prewarm.py"


class TestProviderWarmup(unittest.TestCase):
    def test_linear_representatives_and_pipeline_stages(self):
        torch = Mock()
        torch.cuda.device.return_value = nullcontext()
        torch.inference_mode.return_value = nullcontext()
        torch.zeros.return_value = Mock()
        torch.zeros.return_value.__getitem__ = Mock()
        provider = Mock()
        with patch.dict(sys.modules, {"torch": torch, "flag_gems": provider}):
            module = runpy.run_path(str(SOURCE))
            rows = module["linear_rows"]

            def key(n):
                return 1 << (n - 1).bit_length() if n < 32 else (n + 31) // 32 * 32

            for limit in (0, 1, 3, 17, 32, 33, 65, 838, 2048):
                self.assertEqual(
                    [key(i) for i in rows(limit)],
                    sorted({key(i) for i in range(1, limit + 1)}),
                )
            init = module["prewarm_linear"]
            for _ in range(2):
                init("cuda:0", 2048, False)
            # Four unrestricted projections and the gate above 64 rows.
            self.assertEqual(provider.linear.call_count, 4 * 69 + 62)
            provider.reset_mock()
            init("cuda:0", 2048, True)
            # Last stage adds the final iHC projection and vocabulary head.
            self.assertEqual(provider.linear.call_count, 5 * 69 + 62 + 7)

    def test_all_keys_once_per_worker(self):
        torch = Mock()
        torch.cuda.device.return_value = nullcontext()
        torch.inference_mode.return_value = nullcontext()
        torch.zeros.return_value = Mock()
        torch.zeros.return_value.__getitem__ = Mock()
        torch.empty.return_value = torch.zeros.return_value
        provider = Mock()
        mods = {"torch": torch, "flaggems_vllm.ops.moe_sum": provider}
        with patch.dict(sys.modules, mods):
            module = runpy.run_path(str(SOURCE))
            rows = module["concat_rows"]
            for count in (0, 1, 2, 19, 128, 513, 1024, 2048):
                expected = {(i * 4608 - 1).bit_length() for i in range(1, count + 1)}
                keys = [(i * 4608 - 1).bit_length() for i in rows(count)]
                self.assertEqual(keys, sorted(expected))
            init = module["prewarm_routes"]
            concat = Mock()
            for _ in range(3):
                init("cuda:0", 2048, concat)
            self.assertEqual(concat.call_count, 12)
            provider.moe_sum.assert_called_once()
            init("cuda:1", 64, None)
            provider.moe_sum.assert_called_once()


if __name__ == "__main__":
    unittest.main()
