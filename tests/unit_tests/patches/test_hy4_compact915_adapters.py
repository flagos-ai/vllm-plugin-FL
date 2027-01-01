# SPDX-License-Identifier: Apache-2.0
"""Scoped decode metadata and clamped W8A8 fallback for HY4 Final."""

import math
import os
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3] / "vllm_fl"
DEVICE = os.environ.get("HY4_TEST_DEVICE")
torch = Mock()


class _Builder:
    def build(self, starts, host, out):
        torch.diff(starts, out=out)
        return torch.diff(host)


class TestDecodeLengths(unittest.TestCase):
    def setUp(self):
        torch.reset_mock()
        self.sub = Mock()
        mocked = {
            "torch": torch,
            "flag_gems.ops.sub": SimpleNamespace(sub_func=self.sub),
            "vllm.model_executor.models.deepseek_v2": SimpleNamespace(
                DeepseekV32IndexerCache=object
            ),
            "vllm.v1.attention.backends.mla.indexer": SimpleNamespace(
                DeepseekV32IndexerBackend=object,
                DeepseekV32IndexerMetadataBuilder=_Builder,
            ),
        }
        modules = patch.dict(sys.modules, mocked)
        modules.start()
        self.addCleanup(modules.stop)
        adapter = runpy.run_path(str(ROOT / "models/hy4/c550/indexer_metadata.py"))
        cache = adapter["FinalIndexerCache"]()
        self.builder = cache.get_attn_backend().get_builder_cls()()
        self.starts = Mock(is_cuda=True, ndim=1, dtype=torch.int32, device="cuda:0")
        self.starts.numel.return_value = 5
        self.starts.__getitem__ = Mock(side_effect=[1, 2, 3, 3, 3].__getitem__)
        self.out = Mock(shape=(4,), device="cuda:0", dtype=torch.int32)

    def test_only_local_device_out_uses_sub(self):
        host = [1, 2, 3, 3, 3]
        self.builder.build(self.starts, host, self.out)
        self.sub.assert_called_once_with([2, 3, 3, 3], [1, 2, 3, 3], 1, out0=self.out)
        torch.diff.assert_called_once_with(host)
        _Builder().build(self.starts, host, self.out)
        torch.diff.assert_any_call(self.starts, out=self.out)
        self.sub.assert_called_once()

    def test_other_diff_forms_keep_torch_semantics(self):
        diff = self.builder.build.__globals__["torch"].diff
        diff(self.starts)
        diff(self.starts, 2, out=self.out)
        diff(self.starts, dim=0, out=self.out)
        for obj, name, value in (
            (self.starts, "is_cuda", False),
            (self.starts, "dtype", "int64"),
            (self.starts, "ndim", 2),
            (self.out, "shape", (3,)),
            (self.out, "device", "cuda:1"),
        ):
            with patch.object(obj, name, value):
                diff(self.starts, out=self.out)
        self.sub.assert_not_called()
        self.assertEqual(torch.diff.call_count, 8)


class TestExpertDispatch(unittest.TestCase):
    def test_only_final_positive_limits_override_the_generic_fallback(self):
        moe = "vllm.model_executor.layers.fused_moe"
        provider, profile = Mock(), Mock()
        mocked = {
            "torch": torch,
            "vllm": Mock(),
            moe + ".modular_kernel": Mock(),
            moe + ".activation": Mock(),
            moe + ".experts.triton_moe": SimpleNamespace(TritonExperts=object),
            moe + ".fused_moe": Mock(),
            "vllm_fl": Mock(),
            "vllm_fl.envs": Mock(),
            "vllm_fl.models.hy4.compact915": profile,
            "vllm_fl.models.hy4.c550.experts": provider,
        }
        with patch.dict(sys.modules, mocked):
            mod = runpy.run_path(str(ROOT / "quantization/w8a8/moe_experts.py"))
            apply = mod["FlagGemsW8A8Experts"].apply
            generic = Mock()
            apply.__globals__.update(
                _validate_w8a8_contract=Mock(), _flaggems_fused_experts_impl=generic
            )
            ids = Mock(dtype=torch.int32, device=0, shape=(32, 8))
            mapping = Mock(dtype=torch.int32, device=0, shape=(256,))
            inputs = Mock(dtype=torch.bfloat16, device=0, shape=(32, 6144))
            config = Mock(block_shape=None)
            for final, limit, fast, expected in (
                (True, 2.0, True, None),
                (True, 2.0, False, 256),
                (True, 0.0, False, "generic"),
                (True, None, False, "generic"),
                (False, 2.0, False, "generic"),
            ):
                profile.final_enabled.return_value = final
                ids.is_contiguous.return_value = fast
                provider.reset_mock()
                generic.reset_mock()
                expert = SimpleNamespace(quant_config=config, hy4_clamp_limit=limit)
                apply(
                    expert,
                    Mock(),
                    inputs,
                    Mock(shape=(32, 4096, 6144)),
                    Mock(shape=(32, 6144, 2048)),
                    Mock(),
                    ids,
                    Mock(),
                    256,
                    mapping,
                    None,
                    None,
                    None,
                    None,
                    None,
                    False,
                )
                if expected == "generic":
                    generic.assert_called_once()
                    provider.run_ep.assert_not_called()
                else:
                    generic.assert_not_called()
                    provider.run_ep.assert_called_once()
                    args = provider.run_ep.call_args
                    self.assertEqual(args.args[8], limit)
                    self.assertEqual(args.kwargs["fallback_experts"], expected)


@unittest.skipUnless(DEVICE, "Set HY4_TEST_DEVICE to an idle C550 in the base image")
class TestDeviceAdapters(unittest.TestCase):
    def test_disjoint_expert_workspace(self):
        import torch

        from vllm_fl.models.hy4.c550.experts import _ep_scratch

        device = torch.device(DEVICE)
        for rows in (1, 19, 65, 128, 2048):
            count = rows * 8 * 6144
            hidden = torch.empty((rows, 6144), dtype=torch.bfloat16, device=device)
            storage = hidden.new_empty(count + hidden.numel())
            output = storage[: hidden.numel()].fill_(9)
            w2 = storage[hidden.numel() :].view(rows, 8, 6144)
            before = torch.cuda.memory_allocated(device)
            buf = _ep_scratch(hidden, w2, count)
            self.assertEqual(buf.data_ptr(), w2.data_ptr())
            self.assertEqual(before, torch.cuda.memory_allocated(device))
            buf.zero_()
            self.assertTrue(bool((output == 9).all()))
            for bad in (None, buf[:-1], w2.transpose(1, 2)):
                self.assertNotEqual(
                    _ep_scratch(hidden, bad, count).data_ptr(), buf.data_ptr()
                )

    def test_final_position_order_and_ties(self):
        import hy4_final_topk as provider
        import torch

        self.assertFalse(provider.HAS_TLE)
        select = provider.top_k_per_row_decode
        lengths = torch.tensor([4096, 4096, 2048], device=DEVICE, dtype=torch.int32)
        logits = torch.full((3, 66560), -torch.inf, device=DEVICE)
        logits[0, :4096] = torch.arange(4096, device=DEVICE, dtype=torch.float32)
        logits[1, :4096] = 1
        logits[2, :2048] = 1
        indices = torch.empty((3, 2048), device=DEVICE, dtype=torch.int32)
        previous = None
        for _ in range(3):
            select(logits, 1, lengths, indices, 3, *logits.stride(), 2048)
            result = indices.cpu()
            self.assertEqual(result[0].tolist(), list(range(2048, 4096)))
            self.assertEqual(result[2].tolist(), list(range(2048)))
            self.assertTrue((result[1, 1:] > result[1, :-1]).all())
            self.assertTrue(0 <= result[1, 0] <= result[1, -1] < 4096)
            if previous is not None:
                self.assertTrue(torch.equal(previous, result))
            previous = result

    def test_padded_decode_lengths(self):
        import torch

        from vllm_fl.models.hy4.c550.indexer_metadata import _BuilderOps

        for rows in (1, 19, 32, 64):
            cpu = torch.arange(rows + 1, dtype=torch.int32).clamp_max(19)
            out = torch.full((rows + 1,), -1, dtype=torch.int32, device=DEVICE)
            _BuilderOps().diff(cpu.to(DEVICE), out=out[:rows])
            self.assertTrue(torch.equal(out[:rows].cpu(), torch.diff(cpu)))
            self.assertEqual(out[-1].item(), -1)

    def test_fast_clamp_avoids_autotune(self):
        import torch
        import triton.testing
        from flaggems_vllm.ops.silu_and_mul_with_clamp import (
            silu_and_mul_with_clamp_out,
        )
        from flaggems_vllm.utils.libentry import LibTuner

        from vllm_fl.models.hy4.c550.clamp import packed_clamp
        from vllm_fl.models.hy4.c550.quant import dynamic

        # Exercise new row counts before warming the public reference.
        with torch.cuda.device(DEVICE):
            generator = torch.Generator(device=DEVICE).manual_seed(1901)
            for tokens in (1, 19, 31, 32, 33, 64, 129, 2048):
                with self.subTest(tokens=tokens):
                    gate_up = torch.randn(
                        (tokens * 8, 4096),
                        dtype=torch.bfloat16,
                        device=DEVICE,
                        generator=generator,
                    ).mul_(8)
                    limit = 10.03 if tokens == 33 else 10.0
                    error = AssertionError("Unexpected runtime autotune")
                    with (
                        patch.object(LibTuner, "_bench", side_effect=error),
                        patch.object(triton.testing, "do_bench", side_effect=error),
                    ):
                        actual = packed_clamp(gate_up, limit)
                        codes, scales = dynamic(actual)
                        torch.cuda.synchronize(DEVICE)
                    # Only the reference is allowed to tune, before any KV reservation.
                    reference = torch.empty_like(actual)
                    silu_and_mul_with_clamp_out(
                        *gate_up.chunk(2, dim=-1), reference, limit
                    )
                    expected_codes, expected_scales = dynamic(reference)
                    self.assertTrue(torch.equal(actual, reference))
                    self.assertTrue(torch.equal(codes, expected_codes))
                    self.assertTrue(torch.equal(scales, expected_scales))
                    del (
                        actual,
                        reference,
                        codes,
                        scales,
                        expected_codes,
                        expected_scales,
                    )
                    del gate_up

    def test_clamp_before_w2_on_generic_routes(self):
        import torch

        from vllm.model_executor.layers.fused_moe.activation import MoEActivation

        from vllm_fl.quantization.w8a8.moe_experts import FlagGemsW8A8Experts

        # W1 emits gate=8 and up=-8. W2 is the identity. A plain SiLU would
        # produce approximately -64 instead of silu(2) * -2.
        size = 256
        eye = torch.eye(size, dtype=torch.int32).to(device=DEVICE, dtype=torch.int8)
        w1 = torch.cat((8 * eye, -8 * eye)).unsqueeze(0)
        w2 = eye.unsqueeze(0)
        hidden = torch.ones((4, size), device=DEVICE, dtype=torch.bfloat16)
        config = SimpleNamespace(
            use_int8_w8a8=True,
            per_act_token_quant=True,
            block_shape=None,
            w1_scale=torch.ones((1, 2 * size, 1), device=DEVICE),
            w2_scale=torch.ones((1, size, 1), device=DEVICE),
            w1_bias=None,
            w2_bias=None,
        )
        expert = SimpleNamespace(quant_config=config, hy4_clamp_limit=2.0)
        storage = hidden.new_zeros((4, size * 2))
        out = storage[:, ::2]
        with patch.dict(os.environ, VLLM_FL_HY4_COMPACT915="1", VLLM_FL_HY4_FINAL="1"):
            FlagGemsW8A8Experts.apply(
                expert,
                out,
                hidden,
                w1,
                w2,
                torch.ones((4, 1), device=DEVICE),
                torch.zeros((4, 1), device=DEVICE, dtype=torch.int32),
                MoEActivation.SILU,
                1,
                None,
                None,
                None,
                None,
                None,
                None,
                False,
            )
        expected = torch.full_like(out.cpu(), -4 / (1 + math.exp(-2)))
        torch.testing.assert_close(out.cpu(), expected, atol=0.03, rtol=0)
        self.assertFalse(storage[:, 1::2].count_nonzero().item())


if __name__ == "__main__":
    unittest.main()
