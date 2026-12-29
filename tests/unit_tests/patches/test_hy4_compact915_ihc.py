# SPDX-License-Identifier: Apache-2.0
"""HY4 Final gate dispatch and private FP32 workspace regressions."""

import os
import runpy
import sys
import unittest
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

GATE = Path(__file__).resolve().parents[3] / "vllm_fl/models/hy4/c550/ihc_gate.py"
SCALE = GATE.with_name("ihc_scale.py")


class TestFixedLaunch(unittest.TestCase):
    def test_chunking_preserves_non_inner_reduction_shape(self):
        triton = Mock()
        with patch.dict(
            sys.modules,
            {"torch": Mock(), "triton": triton, "triton.language": triton.language},
        ):
            chunks = runpy.run_path(str(SCALE))["_row_chunks"]

        def reduction_tile(rows):
            # MetaX non-inner sum heuristic on the 104-SM C550.
            k = 1
            while rows * ((6144 + k - 1) // k) > 104 and 2 * k <= 6144:
                k *= 2
            return k, min(4, 8192 // k)

        for rows in range(1, 2049):
            sections = list(chunks(rows))
            if rows <= 256:
                self.assertEqual(sections, [slice(0, rows)])
            cursor = 0
            for section in sections:
                self.assertEqual(section.start, cursor)
                count = section.stop - section.start
                self.assertTrue(1 <= count <= 256)
                self.assertEqual(reduction_tile(count), reduction_tile(rows))
                cursor = section.stop
            self.assertEqual(cursor, rows)

    def test_layout_and_private_destination(self):
        torch, triton = Mock(), Mock()
        torch.cuda.device.return_value = nullcontext()
        triton.jit.side_effect = lambda fn: MagicMock()
        with patch.dict(
            sys.modules,
            {"torch": torch, "triton": triton, "triton.language": triton.language},
        ):
            impl = runpy.run_path(str(SCALE))
        gate, dest = Mock(), Mock()
        gate.stride.return_value = (8, 1)
        launch = impl["_stream_product"]
        for rows in (1, 64, 65, 1023, 2048):
            src = Mock(shape=(rows, 4, 6144), ndim=3)
            src.stride.side_effect = (6144, 0, 1).__getitem__
            self.assertIs(impl["scale_streams"](src, gate, dest), dest)
            launch.__getitem__.assert_called_with((6, rows * 4))
            launch.__getitem__.return_value.assert_called_with(
                src, gate, dest, 6144, 0, 1, 8, 1, 1024, num_warps=4
            )
            src.new_empty.assert_not_called()
            delta = Mock(shape=(rows, 6144), ndim=2)
            delta.stride.side_effect = (12288, 2).__getitem__
            out = impl["scale_streams"](delta, gate)
            delta.new_empty.assert_called_with((rows, 4, 6144), dtype=torch.float32)
            launch.__getitem__.return_value.assert_called_with(
                delta, gate, out, 12288, 0, 2, 8, 1, 1024, num_warps=4
            )
        triton.autotune.assert_not_called()


class TestDecodeGate(unittest.TestCase):
    """Check the real dispatch guards and ABI without loading torch or mcBLAS."""

    def setUp(self):
        torch = Mock()
        torch.cuda.device.return_value = nullcontext()
        self.stream = torch.cuda.current_stream.return_value
        self.fallback = torch.nn.functional.linear
        with patch.dict(sys.modules, torch=torch):
            self.decode = runpy.run_path(str(GATE))["decode_gate"]
        self.handle = Mock()
        self.handle.lib.mcblasSetStream.return_value = 0
        self.handle.lib.mcblasSgemm.return_value = 0
        self.decode.__globals__["_Handle"] = Mock(return_value=self.handle)
        self.x = Mock(is_cuda=True, device=0, dtype=torch.float32, ndim=2)
        self.w = Mock(shape=(8, 24576), device=0, dtype=torch.float32)
        self.x.is_contiguous.return_value = self.w.is_contiguous.return_value = True

    def test_small_gate_tracks_stream_and_uses_transposed_weight(self):
        for n, stream in ((1, 17), (32, 17), (64, 21)):
            self.x.shape = (n, 24576)
            self.stream.cuda_stream = stream
            out = self.decode(self.x, self.w)
            self.x.new_empty.assert_called_with((n, 8))
            self.assertIs(out, self.x.new_empty.return_value)
            args = self.handle.lib.mcblasSgemm.call_args.args
            self.assertEqual(args[1:6], (1, 0, 8, n, 24576))
            self.assertEqual(
                args[7:11], (self.w.data_ptr(), 24576, self.x.data_ptr(), 24576)
            )
        self.assertEqual(self.handle.lib.mcblasSgemm.call_count, 3)
        self.assertEqual(
            self.handle.lib.mcblasSetStream.call_args_list,
            [call(self.handle.value, 17), call(self.handle.value, 21)],
        )
        self.fallback.assert_not_called()

    def test_only_odd_multirow_gates_copy_one_row(self):
        for rows in range(1, 65):
            with self.subTest(rows=rows):
                x = MagicMock(
                    is_cuda=True,
                    device=0,
                    dtype=self.w.dtype,
                    ndim=2,
                    shape=(rows, 24576),
                )
                x.is_contiguous.return_value = True
                padding = rows > 1 and rows % 2 == 1
                workspace, dest = MagicMock(), MagicMock()
                x.new_empty.return_value = workspace if padding else dest
                workspace.new_empty.return_value = dest
                result = self.decode(x, self.w)
                argv = self.handle.lib.mcblasSgemm.call_args.args
                self.assertEqual(argv[1:6], (1, 0, 8, rows + int(padding), 24576))
                self.assertEqual(argv[12], dest.data_ptr())
                if padding:
                    x.new_empty.assert_called_once_with((rows + 1, 24576))
                    workspace.new_empty.assert_called_once_with((rows + 1, 8))
                    self.assertEqual(argv[9], workspace.data_ptr())
                    self.assertEqual(
                        workspace.__getitem__.call_args_list,
                        [call(slice(None, rows)), call(slice(rows, None))],
                    )
                    self.assertEqual(
                        workspace.__getitem__.return_value.copy_.call_count, 2
                    )
                    x.__getitem__.assert_called_once_with(slice(None, 1))
                    dest.__getitem__.assert_called_once_with(slice(None, rows))
                    self.assertIs(result, dest.__getitem__.return_value)
                else:
                    self.assertEqual(argv[9], x.data_ptr())
                    x.new_empty.assert_called_once_with((rows, 8))
                    self.assertIs(result, dest)
        self.fallback.assert_not_called()

    def test_outside_decode_contract_uses_linear(self):
        self.x.shape = (64, 24576)
        for obj, key, value in (
            (self.x, "shape", (0, 24576)),
            (self.x, "shape", (65, 24576)),
            (self.w, "shape", (4, 24576)),
            (self.x, "is_cuda", False),
            (self.w, "device", 1),
            (self.w, "dtype", "bfloat16"),
            (self.x, "is_contiguous", lambda: False),
            (self.w, "is_contiguous", lambda: False),
        ):
            with self.subTest(key=key, value=value), patch.object(obj, key, value):
                self.assertIs(self.decode(self.x, self.w), self.fallback.return_value)
                self.fallback.assert_called_with(self.x, self.w)
        self.handle.lib.mcblasSgemm.assert_not_called()


@unittest.skipUnless(
    find_spec("torch") and find_spec("vllm"), "requires the installed vLLM runtime"
)
class TestPrefillHC(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("HY4_TEST_DEVICE", "").startswith("cuda"), "requires C550"
    )
    def test_chunked_products_match_full_reduction_and_write(self):
        import torch

        from vllm_fl.models.hy4.c550.ihc_scale import (
            collapse_streams,
            scale_streams,
            write_streams,
        )

        device = os.environ["HY4_TEST_DEVICE"]
        with torch.inference_mode():
            for n, heads in (
                (16, 4),
                (19, 1),
                (64, 4),
                (65, 1),
                (256, 4),
                (257, 4),
                (513, 1),
                (1023, 4),
                (2048, 4),
            ):
                with self.subTest(rows=n, heads=heads):
                    x = torch.randn(n, heads, 6144, dtype=torch.bfloat16)
                    streams = x.to(device).expand(-1, 4, -1)
                    delta = torch.randn(n, 12288, dtype=x.dtype).to(device)[:, ::2]
                    gates = torch.randn(n, 8, dtype=torch.float32).to(device)
                    read, write = gates.split(4, dim=1)
                    # Cancellation distinguishes the reduction orders on the
                    # last row of a batch that would otherwise have a tiny tail.
                    if heads == 4:
                        streams[-1, :, 0] = torch.tensor(
                            [2.0**25, 1.0, -(2.0**25), 1.0], dtype=x.dtype
                        ).to(device)
                        read[-1].fill_(1.0)
                    expected = scale_streams(streams, read).sum(dim=1).to(x.dtype)
                    actual = collapse_streams(streams, read)
                    self.assertEqual(actual.dtype, x.dtype)
                    self.assertTrue(actual.is_contiguous())
                    self.assertTrue(torch.equal(actual, expected))
                    expected = scale_streams(delta, write).add_(streams).to(x.dtype)
                    actual = write_streams(streams, delta, write)
                    self.assertEqual(actual.dtype, x.dtype)
                    self.assertTrue(actual.is_contiguous())
                    self.assertTrue(torch.equal(actual, expected))

    @unittest.skipUnless(
        os.environ.get("HY4_TEST_DEVICE", "").startswith("cuda"), "requires C550"
    )
    def test_cold_and_repeated_scale(self):
        import torch
        from triton.runtime.autotuner import Autotuner

        from vllm_fl.models.hy4.c550.ihc_scale import scale_gates, scale_streams

        device = os.environ["HY4_TEST_DEVICE"]
        with torch.inference_mode():
            for n in (1, 19, 64, 65, 127, 128, 1023, 1024, 2048):
                with self.subTest(rows=n):
                    # Goldens run on the host, outside the active GPU overrides.
                    g = torch.randn(n, 8)
                    norm = torch.randn(n, 1)
                    scalar = torch.randn(())
                    x = torch.randn(n, 6144, dtype=torch.bfloat16)
                    d = torch.randn(n, 12288, dtype=torch.bfloat16)
                    gates, factor, scale = (
                        g.to(device),
                        norm.to(device),
                        scalar.to(device),
                    )
                    streams = x.to(device).unsqueeze(1).expand(-1, 4, -1)
                    delta = d.to(device)[:, ::2]
                    dest = torch.empty(
                        streams.shape, dtype=torch.float32, device=device
                    )
                    for _ in range(2):
                        with patch.object(
                            Autotuner,
                            "_bench",
                            side_effect=AssertionError("unexpected tuning"),
                        ):
                            proj = scale_gates(gates, factor)
                            read = scale_gates(gates[:, 4:], scale)
                            product = scale_streams(streams, gates[:, :4], dest)
                            update = scale_streams(delta, gates[:, 4:])
                        self.assertIs(product, dest)
                        self.assertTrue(update.is_contiguous())
                        self.assertTrue(torch.equal(proj.cpu(), g * norm))
                        self.assertTrue(torch.equal(read.cpu(), g[:, 4:] * scalar))
                        self.assertTrue(
                            torch.equal(
                                product.cpu(), g[:, :4, None] * x.float()[:, None]
                            )
                        )
                        self.assertTrue(
                            torch.equal(
                                update.cpu(), g[:, 4:, None] * d[:, None, ::2].float()
                            )
                        )
                        del update

    def test_private_storage_and_reference_math(self):
        import torch

        from vllm_fl.models.hy4 import model

        device = os.environ.get("HY4_TEST_DEVICE", "cpu")
        cfg = SimpleNamespace(
            hc_mult=4,
            hidden_size=6144,
            hc_magnitude=2.0,
            hc_eps=1e-6,
            rms_norm_eps=1e-5,
        )
        with (
            torch.random.fork_rng(devices=[]),
            torch.inference_mode(),
            patch.dict(os.environ, VLLM_FL_HY4_COMPACT915="1", VLLM_FL_HY4_FINAL="1"),
        ):
            torch.default_generator.manual_seed(19)
            conn = model.HYV4HyperConnection(cfg)
            head = model.HYV4HyperHead(cfg)
            for module in (conn, head):
                for param in module.parameters():
                    param.normal_(std=0.015)
                module.to(device)
            if device.startswith("cuda"):
                from vllm_fl.models.hy4.c550 import ihc_gate

                # Exercise the real C550 library and check that only the eight
                # iHC gates, not the four final-head gates, take this path.
                flat = torch.randn(64, 24576).to(device)
                with patch.object(
                    ihc_gate, "decode_gate", wraps=ihc_gate.decode_gate
                ) as call_gate:
                    x = flat.bfloat16().view(64, 4, 6144)
                    conn.read(x)
                    head(x)
                    call_gate.assert_called_once()
                ref = flat.cpu().double() @ conn.hc_fn.cpu().double().T
                for n in (1, 3, 15, 16, 17, 18, 19, 31, 32, 33, 63, 64):
                    with self.subTest(rows=n):
                        gate = ihc_gate.decode_gate(flat[:n], conn.hc_fn)
                        self.assertEqual(gate.shape, (n, 8))
                        torch.testing.assert_close(
                            gate.cpu(), ref[:n].float(), rtol=2e-5, atol=1e-4
                        )
            for rows, width in ((65, 1), (2048 if device != "cpu" else 256, 4)):
                with self.subTest(rows=rows, width=width):
                    x = (
                        torch.randn(rows, width, 6144, dtype=torch.bfloat16)
                        .to(device)
                        .expand(-1, 4, -1)
                    )
                    delta = torch.randn(rows, 6144, dtype=x.dtype).to(device)
                    before, branch = x.clone(), delta.clone()
                    self.assertFalse(model._bounded_hc(x[:64]))
                    self.assertFalse(model._bounded_hc(x[:65].float()))
                    with torch.enable_grad():
                        self.assertFalse(model._bounded_hc(x))
                    self.assertEqual(model._bounded_hc(x), x.is_cuda)
                    with patch.dict(os.environ, VLLM_FL_HY4_FINAL="0"):
                        self.assertFalse(model._bounded_hc(x))
                        ref, ref_gate = conn.read(x)
                        ref_write = conn.write(x, delta, ref_gate)
                        ref_head = head(x)
                    hidden, gate = conn.read(x)
                    written = conn.write(x, delta, gate)
                    for actual, expected in (
                        (hidden, ref),
                        (gate, ref_gate),
                        (written, ref_write),
                        (head(x), ref_head),
                        (x, before),
                        (delta, branch),
                    ):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
