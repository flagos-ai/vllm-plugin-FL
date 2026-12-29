# SPDX-License-Identifier: Apache-2.0
"""Check HY4 direct and spatial prefill against the V1 workspace contract."""

import math
import os
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

SOURCE = Path(__file__).resolve().parents[3] / "vllm_fl/models/hy4/c550/workspace.py"


class TestWorkspace(unittest.TestCase):
    def test_mixed_union_fits_spatial_reservation_and_clears_bitmap(self):
        with patch.dict(sys.modules, torch=Mock()):
            module = runpy.run_path(str(SOURCE))
        union = module["union_workspace"]
        acquire = Mock(return_value=[Mock() for _ in range(5)])
        union.__globals__["_borrow"] = acquire
        for rows, packs, width in ((3, 1, 512), (2048, 1023, 2048), (261, 65, 2048)):
            buffers = union(rows, packs, width, "cuda:0")
            buffers[1].zero_.assert_called_once_with()
            buffers[1].zero_.reset_mock()
            specs = acquire.call_args.args[0]
            self.assertEqual(specs[2][0], (rows, 2048))
            self.assertEqual(specs[3][0], (min(packs, 64), 32, width))
            reserved = module["_spatial_specs"](rows, rows // 2, 4096)
            self.assertLessEqual(
                sum(math.prod(shape) for shape, _ in specs),
                sum(math.prod(shape) for shape, _ in reserved),
            )

    def test_spatial_working_set_is_bounded_and_bitmaps_start_empty(self):
        torch = Mock()
        pool = Mock()
        buffers = [Mock(device="cuda:0") for _ in range(5)]
        pool.get_simultaneous.return_value = buffers
        api = SimpleNamespace(
            current_workspace_manager=lambda: pool,
            is_workspace_manager_initialized=lambda: True,
        )
        with patch.dict(sys.modules, {"torch": torch, "vllm.v1.worker.workspace": api}):
            module = runpy.run_path(str(SOURCE))
            reserve = module["reserve_prefill_workspace"]
            reserve(2048, 2048, "cuda:0")
            pool.get_simultaneous.assert_not_called()
            reserve(2048, 4096, "cuda:0")
            pool.get_simultaneous.assert_called_once()
            for rows, packs, width in (
                (2048, 1024, 4096),
                (258, 65, 3072),
                (9, 2, 2560),
                (2048, 512, 4096),
            ):
                buffers[1].zero_.reset_mock()
                module["spatial_workspace"](rows, packs, width, "cuda:0")
                buffers[1].zero_.assert_called_once_with()
                specs = pool.get_simultaneous.call_args.args
                wave = min(packs, 64)
                self.assertEqual(
                    specs,
                    (
                        ((rows,), torch.int32),
                        ((packs, width // 32), torch.int32),
                        ((wave, 4, width), torch.int32),
                        ((wave, 32, width), torch.float32),
                        ((packs, width // 128), torch.uint8),
                    ),
                )
                total = sum(
                    math.ceil(math.prod(shape) * size / 256) * 256
                    for (shape, _), size in zip(specs, (4, 4, 4, 4, 1), strict=True)
                )
                self.assertLessEqual(total, 37 * 1024**2)
            torch.empty.assert_not_called()

    def test_profile_covers_mixed_batches_without_growth(self):
        torch = Mock()
        pool = Mock()
        view = SimpleNamespace(device="cuda:0")
        pool.get_simultaneous.return_value = [view] * 4
        api = SimpleNamespace(
            current_workspace_manager=lambda: pool,
            is_workspace_manager_initialized=lambda: True,
        )
        with patch.dict(sys.modules, {"torch": torch, "vllm.v1.worker.workspace": api}):
            request = runpy.run_path(str(SOURCE))["direct_workspace"]
            for rows, active in ((2048, 2048), (64, 64), (63, 63), (67, 3), (2, 2)):
                request(rows, active, "cuda:0")
                wave = min(active, 63)
                specs = pool.get_simultaneous.call_args.args
                self.assertEqual(
                    specs,
                    (
                        ((rows, 2048), torch.int32),
                        ((rows,), torch.int32),
                        ((wave, 32, 8, 512), torch.float32),
                        ((wave, 32, 8, 2), torch.float32),
                    ),
                )
                allocation = sum(
                    math.ceil(math.prod(shape) * 4 / 256) * 256 for shape, _ in specs
                )
                self.assertLessEqual(allocation, 48 * 1024**2)
            torch.empty.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "wrong device"):
                request(67, 3, "cuda:1")

    def test_scratch_reused_across_layers_with_real_manager(self):
        try:
            import torch

            from vllm.v1.worker import workspace
        except ImportError:
            self.skipTest("requires vLLM and PyTorch")
        device = torch.device("cpu")
        manager = workspace.WorkspaceManager(device)
        module = runpy.run_path(str(SOURCE))
        request = module["direct_workspace"]
        with (
            patch.object(workspace, "current_workspace_manager", return_value=manager),
            patch.object(
                workspace, "is_workspace_manager_initialized", return_value=True
            ),
        ):
            module["reserve_prefill_workspace"](2048, 66560, device)
            manager.lock()
            for rows, packs, width in (
                (2048, 512, 4096),
                (4, 1, 2560),
                (258, 65, 3584),
            ):
                # Simulate a different layer using the pool first.
                scratch = request(2048, 2048, device)
                scratch[0].fill_(-1)
                ptr = scratch[0].data_ptr()
                del scratch
                views = module["spatial_workspace"](rows, packs, width, device)
                self.assertEqual(ptr, views[0].data_ptr())
                self.assertFalse(views[1].any().item())
                for left, right in zip(views, views[1:]):
                    self.assertLessEqual(
                        left.data_ptr() + left.nbytes, right.data_ptr()
                    )
            for rows, wave in ((2048, 64), (66, 2), (77, 64)):
                buffers = request(rows, wave, device)
                nxt = request(rows, wave, device)
                self.assertEqual(
                    [x.data_ptr() for x in buffers], [x.data_ptr() for x in nxt]
                )
                for left, right in zip(buffers, buffers[1:]):
                    self.assertLessEqual(
                        left.data_ptr() + left.nbytes, right.data_ptr()
                    )

    @unittest.skipUnless(os.getenv("HY4_TEST_DEVICE"), "requires an idle C550")
    def test_mixed_prefill_reuses_dirty_storage_and_clears_tail_wave(self):
        import torch

        from vllm.v1.worker import workspace

        from vllm_fl.models.hy4.c550.plan import plan_prefill
        from vllm_fl.models.hy4.c550.prefill import run_prefill
        from vllm_fl.models.hy4.c550.workspace import reserve_prefill_workspace

        device = torch.device(os.environ["HY4_TEST_DEVICE"])
        manager = workspace.WorkspaceManager(device)
        with (
            torch.cuda.device(device),
            torch.inference_mode(),
            patch.object(workspace, "current_workspace_manager", return_value=manager),
            patch.object(
                workspace, "is_workspace_manager_initialized", return_value=True
            ),
        ):
            reserve_prefill_workspace(2048, 66560, device)
            manager.lock()

            def prefix(n):
                # The mixed-batch prefix may overwrite the entire spatial scratch.
                manager.get_simultaneous(((37 * 1024**2,), torch.uint8))[0].fill_(1)
                return torch.full((n, 8, 512), 3, dtype=torch.bfloat16, device=device)

            for rows, width in ((258, 4096), (7, 2560), (258, 4096)):
                plan = plan_prefill([0, 1, rows], [8, width], rows, width // 64)
                table = torch.arange(width // 64, dtype=torch.int32).repeat(2, 1)
                step = (
                    plan,
                    table.to(device),
                    torch.tensor(plan.requests, dtype=torch.int32, device=device),
                    torch.tensor(plan.refs, dtype=torch.int32, device=device),
                    None,
                )
                q = torch.zeros((rows, 8, 576), dtype=torch.bfloat16, device=device)
                kv = torch.full((width, 1, 576), 2, dtype=q.dtype, device=device)
                kv[-1].fill_(-2)
                ids = torch.full((rows, 2048), -1, dtype=torch.int32, device=device)
                ids[:, 0] = 0
                ids[-1, 0] = width - 1
                sink = torch.zeros(8, dtype=torch.float32, device=device)
                out = run_prefill(step, q, kv, ids, sink, 0.0625, prefix)
                # With Q=0 and one key, the sink halves the value. The 65th
                # pack must not retain counts from the first wave.
                expected = torch.ones((rows, 8, 512), dtype=q.dtype)
                expected[0] = 3
                expected[-1] = -1
                self.assertTrue(torch.equal(out.cpu(), expected))
