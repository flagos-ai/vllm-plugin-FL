# SPDX-License-Identifier: Apache-2.0
"""Exercise startup tuning policy without a device or a pre-populated cache."""

import os
import runpy
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

FILL = Path(__file__).resolve().parents[3] / "vllm_fl/models/hy4/c550/fill.py"


class TestFill(unittest.TestCase):
    def test_checks_each_active_key_once_and_serializes_only_disk_writers(self):
        torch = Mock(float32="torch.float32", inf=float("inf"))
        torch.cuda.device.return_value = nullcontext()
        tuner = SimpleNamespace(cache_results=True, best_config=object(), cache={})

        def populate(shape, value, **kwargs):
            self.assertEqual(value, -float("inf"))
            tuner.cache[(shape[0] * shape[1], str(kwargs["dtype"]))] = tuner.best_config

        torch.full.side_effect = populate
        provider = SimpleNamespace(
            full=SimpleNamespace(__globals__={"full_kernel_scale": tuner})
        )
        modules = {
            "torch": torch,
            "flag_gems": provider,
            "vllm_fl.utils": SimpleNamespace(use_flaggems_op=lambda _: True),
        }
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, TRITON_CACHE_DIR=tmp),
            patch.dict(sys.modules, modules),
            patch("fcntl.flock") as lock,
        ):
            mod = runpy.run_path(str(FILL))
            warm = mod["prewarm"]
            with patch.object(mod["logger"], "warning") as warn:
                warm("cuda:0", 66560, 64)
                warm("cuda:0", 66560, 64)
                self.assertEqual(torch.full.call_count, 64)
                lock.assert_called_once()
                warn.assert_not_called()
                torch.cuda.synchronize.assert_called_once_with("cuda:0")
                tuner.cache_results = False
                torch.full.side_effect = None
                warm("cuda:0", 8192, 32)
                lock.assert_called_once()
                warn.assert_called_once()
