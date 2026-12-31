# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests. Never initialise a device or run a model at collection."""

import hashlib
from contextlib import ExitStack, nullcontext
from threading import Thread
from types import SimpleNamespace as S
from unittest import TestCase
from unittest.mock import patch

import torch

from vllm_fl import fp32_guard
from vllm_fl.models.mimo_v2 import combo, multimodal as mm, prefill


class TestAdapters(TestCase):
    def test_window_and_packing(self):
        rng = torch.Generator().manual_seed(71)
        q, k, v = [torch.randn(149, 2, 16, generator=rng) for _ in range(3)]
        offsets = [0, 71, 149]
        actual = mm.separate(q, k, v, offsets, 64, 0.25)
        ref = []
        for lo, hi in zip(offsets, offsets[1:]):
            x, y, z = [t[lo:hi].transpose(0, 1) for t in (q, k, v)]
            ix = torch.arange(hi - lo)
            scores = x @ y.transpose(-2, -1) * 0.25
            scores.masked_fill_((ix[:, None] - ix).abs() > 64, -torch.inf)
            ref.append((scores.softmax(-1) @ z).transpose(0, 1))
        torch.testing.assert_close(actual, torch.cat(ref))
        with self.assertRaises(ValueError):
            mm.separate(q, k, v, [0, 71, 71, 149], 64, 0.25)

    def test_audio_bmm_provider(self):
        q, k, v = [
            torch.randn(101, 2, 64, generator=torch.Generator().manual_seed(i))
            for i in range(3)
        ]
        cuts = torch.tensor([0, 101], dtype=torch.int32)
        calls = []

        def product(a, b):
            calls.append((tuple(a.shape), tuple(b.shape), a.dtype, b.dtype))
            return torch.bmm(a, b)

        ref = mm.packed(q, k, v, cuts, 101, False, (-1, -1))
        got = mm.packed(q, k, v, cuts, 101, False, (-1, -1), bmm=product)
        torch.testing.assert_close(ref, got, rtol=0, atol=0)
        self.assertEqual(
            calls,
            [
                ((2, 101, 64), (2, 64, 101), torch.float32, torch.float32),
                ((2, 101, 101), (2, 101, 64), torch.float32, torch.float32),
            ],
        )

    def test_audio_bmm_error_propagates(self):
        q = torch.zeros(3, 1, 64)
        cuts = torch.tensor([0, 3], dtype=torch.int32)
        with patch.object(
            torch, "bmm", side_effect=RuntimeError("submission failed")
        ) as product:
            with self.assertRaisesRegex(RuntimeError, "submission failed"):
                mm.packed(q, q, q, cuts, 3, False, (-1, -1), bmm=product)
            product.assert_called_once()

    def test_audio_both_directions(self):
        rng = torch.Generator().manual_seed(86)
        q, k, v = [torch.randn(17, 2, 16, generator=rng) for _ in range(3)]
        cuts = torch.tensor([0, 1, 17], dtype=torch.int32)
        for causal in (False, True):
            actual = mm.packed(q, k, v, cuts, 16, causal, (4, 2), chunk=5)
            for l, r in [(0, 1), (1, 17)]:
                x, y, z = [t[l:r].transpose(0, 1) for t in (q, k, v)]
                scores = torch.bmm(x, y.transpose(1, 2)) * 0.25
                mask = torch.tensor(
                    [
                        [i - 4 <= j <= i + (0 if causal else 2) for j in range(r - l)]
                        for i in range(r - l)
                    ]
                )
                expected = torch.bmm(
                    scores.masked_fill(~mask, -torch.inf).softmax(-1), z
                )
                # CPU bmm selects different reductions for different row counts.
                # The exact comparison must use the original launch geometry.
                block_ref = []
                for j in range(0, r - l, 5):
                    block = (
                        torch.matmul(
                            x.contiguous()[:, j : j + 5],
                            y.contiguous().transpose(-2, -1),
                        )
                        * 0.25
                    )
                    masked = torch.where(mask[j : j + 5], block, -torch.inf)
                    block_ref.append(
                        torch.matmul(
                            torch.ops.aten._safe_softmax.default(masked, -1, None),
                            z.contiguous(),
                        )
                    )
                same = torch.cat(block_ref, 1).transpose(0, 1)
                dense = expected.transpose(0, 1)
                print(
                    "diagnosticDense",
                    causal,
                    l,
                    "maxAbs",
                    (dense - same).abs().max().item(),
                )
                self.assertTrue(torch.equal(actual[l:r], same))
                self.assertTrue(torch.isfinite(actual).all())
        with self.assertRaises(ValueError):
            mm.packed(q, k, v, cuts, 15, False, (4, 2))

    def test_q_only(self):
        q = torch.arange(4101).view(1, 4101, 1, 1)

        def forward(x, k, v, **kw):
            self.assertIs(k, q)
            self.assertIs(v, q)
            self.assertLessEqual(x.size(1), 512)
            return x.clone()

        self.assertTrue(torch.equal(mm.rows(forward, q, q, q, 1, False), q))

    def test_small_audio(self):
        q = torch.ones(1, 1, 3, 16)
        for causal in (True, False):
            k, v, m = mm.expand_keys(q, q, q, None, causal)
            self.assertTrue(torch.equal(k[..., :3, :], q))
            self.assertTrue(torch.equal(k, v))
            self.assertFalse(m[..., 3:].any())
            self.assertEqual(m.sum().item(), 6 if causal else 9)
        for size in (1, 7, 15, 16):
            a = torch.ones(2, 4, size)
            b = torch.ones(2, size, 12)
            with mm.LocalSmallK():
                y = torch.bmm(a, b)
            self.assertTrue(torch.equal(y, torch.bmm(a, b)))

    def test_owner_rollback(self):
        class Layer:
            f = 3

        obj = Layer()
        with self.assertRaises(RuntimeError), ExitStack() as stack:
            mm.bind(stack, obj, "f", 7)
            mm.bind(stack, obj, "new", object())
            raise RuntimeError("injected")
        self.assertEqual(vars(obj), {})
        with ExitStack() as stack:
            mm.bind(stack, obj, "f", 7)
            obj.f = 9
        self.assertEqual(obj.f, 9)

    def test_worker_handle_scope(self):
        with self.assertRaises(RuntimeError):
            prefill.handles_for(0, lambda d: object())
        with ExitStack() as ex:
            factory = lambda d: object()
            with prefill.handle_scope(S(exit=ex)):
                a = prefill.handles_for(0, factory)
                self.assertIs(a, prefill.handles_for(0, factory))
                self.assertIsNot(a, prefill.handles_for(1, factory))
            with prefill.handle_scope(S(exit=ex)):
                self.assertIsNot(a, prefill.handles_for(0, factory))

    def test_fp32_load(self):
        ref = torch.linspace(-1, 1, 256, dtype=torch.float32)
        key = "model.layers.1.mlp.gate.e_score_correction_bias"
        param = torch.nn.Parameter(torch.empty_like(ref))
        loaded = set()
        with patch.dict(
            fp32_guard._DIGESTS,
            {key: hashlib.sha256(ref.numpy().tobytes()).hexdigest()},
        ):
            fp32_guard.attach(param, "model.layers.1.mlp", loaded)
            with self.assertRaises(ValueError):
                param.weight_loader(param, ref.bfloat16())
            with self.assertRaises(ValueError):
                param.weight_loader(param, ref.bfloat16().float())
            self.assertFalse(loaded)
            param.weight_loader(param, ref)
            self.assertTrue(torch.equal(param, ref))
            self.assertEqual(loaded, {key})

    def test_combo_predicates(self):
        def node(size, n):
            reads = [S(name=str(i)) for i in range(n)]
            return S(
                group=("gpu", (size, 1)),
                read_writes=S(reads=reads),
                is_reduction=lambda: False,
                is_template=lambda: False,
            )

        g = [node(i, 1) for i in (2, 2, 16)] + [node(1, 3), node(8, 3)]
        self.assertTrue(combo.signature(g))
        self.assertFalse(combo.signature(g[:-1]))
        self.assertFalse(combo.signature(g[:-1] + [node(7, 3)]))
        graph = S(
            graph=S(
                nodes=[
                    S(target="split", args=(0, [1536, 192, 128])),
                    S(target="index_select"),
                    S(target="mul", args=(0, 0.707)),
                ]
                + [S(target="cat")] * 4
            )
        )
        self.assertTrue(combo.candidate_graph(graph))
        graph.graph.nodes[0].args = (0, [1536, 128, 128])
        self.assertFalse(combo.candidate_graph(graph))

    def test_compile_scope(self):
        class Adapter:
            def compile(self, graph, inputs, config, interval, key):
                if key == "fail":
                    raise RuntimeError("injected")
                return config["combo_kernels"]

        gm = S(graph=S(nodes=[]))
        args = (gm, [], {"combo_kernels": True}, None)
        before = Adapter.compile
        with self.assertRaises(RuntimeError), combo.compilation_scope([Adapter]):
            self.assertFalse(Adapter().compile(*args))
            seen = []
            other = Thread(target=lambda: seen.append(Adapter().compile(*args)))
            other.start()
            other.join()
            self.assertEqual(seen, [True])
            Adapter().compile(*args, key="fail")
        self.assertIs(Adapter.compile, before)
        self.assertTrue(args[2]["combo_kernels"])

    def test_checkpoint_hook_cleanup(self):
        import sys
        from types import ModuleType

        class MoE(torch.nn.Module):
            def __init__(self, config, prefix="", is_nextn=False):
                super().__init__()
                self.gate = torch.nn.Linear(4, 256)
                self.gate.e_score_correction_bias = torch.nn.Parameter(
                    torch.empty(256, dtype=torch.bfloat16)
                )
                self.retained = self.gate.e_score_correction_bias

        before = MoE.__init__
        name = "vllm.model_executor.models.mimo_v2"
        mod = ModuleType(name)
        mod.MiMoV2MoE = MoE
        key = "model.layers.1.mlp.gate.e_score_correction_bias"
        ref = torch.linspace(-1, 1, 256)
        hashes = {key: hashlib.sha256(ref.numpy().tobytes()).hexdigest()}
        with (
            patch.dict(sys.modules, {name: mod}),
            patch.dict(fp32_guard._DIGESTS, hashes, clear=True),
        ):
            with fp32_guard.loading():
                gate = MoE(None, "model.layers.1.mlp")
                self.assertIs(gate.retained, gate.gate.e_score_correction_bias)
                self.assertEqual(gate.retained.dtype, torch.float32)
                gate.retained.weight_loader(gate.retained, ref)
            with (
                self.assertRaisesRegex(RuntimeError, "incomplete"),
                fp32_guard.loading(),
            ):
                pass
            self.assertIs(MoE.__init__, before)
            self.assertEqual(MoE(None).retained.dtype, torch.bfloat16)

    def test_combo_target_and_exception(self):
        class Scheduler:
            group_algorithm_for_combo_kernels = staticmethod(lambda schedule: schedule)
            combinable_nodes = staticmethod(lambda nodes: nodes)

            @staticmethod
            def set_group_algorithm_for_combo_kernels(fn):
                Scheduler.group_algorithm_for_combo_kernels = fn

        def node(size, n):
            reads = [S(name=str(i)) for i in range(n)]
            return S(
                group=("gpu", (size, 1)),
                read_writes=S(reads=reads),
                is_reduction=lambda: False,
                is_template=lambda: False,
            )

        group = [node(i, 1) for i in (2, 2, 16)] + [node(1, 3), node(8, 3)]
        graph = S(
            graph=S(
                nodes=[
                    S(target="split", args=(0, [1536, 192, 128])),
                    S(target="index_select"),
                    S(target="mul", args=(0, 0.707)),
                ]
                + [S(target="cat")] * 4
            )
        )
        old = vars(Scheduler)["group_algorithm_for_combo_kernels"]
        with (
            patch.object(combo, "one_lane", return_value=nullcontext()),
            self.assertRaises(ArithmeticError),
            combo.narrowed(graph, dict(combo_kernels=True), Scheduler),
        ):
            self.assertEqual(
                Scheduler.group_algorithm_for_combo_kernels([group, group]), []
            )
            self.assertEqual(
                Scheduler.group_algorithm_for_combo_kernels([group, group[:2]]),
                [group],
            )
            raise ArithmeticError("compile failure")
        self.assertIs(vars(Scheduler)["group_algorithm_for_combo_kernels"], old)

    def test_mm_rollback_then_reinstall(self):
        import sys
        from types import ModuleType

        # The second binding fails after the first has modified the instance.
        m = ModuleType("vllm")
        m.vllm_flash_attn = S(
            flash_attn_varlen_func=None, FA2_AVAILABLE=False, FA3_AVAILABLE=False
        )
        tower = type("MiMoVisionTransformer", (), {})()
        model = S(modules=lambda: [tower])

        def install_vision(instance, stack, native):
            self.assertFalse(native)
            mm.bind(stack, instance, "forward", object())

        with (
            patch.dict(sys.modules, {"vllm": m}),
            patch.object(mm, "_safe_softmax"),
            patch.object(mm, "_vision", side_effect=install_vision),
        ):
            with ExitStack() as stack:
                owner = S(exit=stack)
                with (
                    patch.object(mm, "_audio", side_effect=RuntimeError("injected")),
                    self.assertRaisesRegex(RuntimeError, "injected"),
                ):
                    mm.install(model, owner)
                self.assertFalse(vars(tower))
                self.assertFalse(hasattr(owner, "omni_model"))
                with patch.object(mm, "_audio") as audio:
                    mm.install(model, owner)
                    mm.install(model, owner)
                    self.assertEqual(audio.call_count, 1)
            self.assertFalse(vars(tower))
            self.assertFalse(hasattr(owner, "omni_model"))

    def test_history_validation_before_launch(self):
        from vllm_fl.worker.mimo_state import validate_host_edits

        validate_host_edits(64, 66560, [(0, 66559, 0, 1)], 1)
        for edits, size in [
            ([(0, 66560, 0, 1)], 1),
            ([(1, 1, 0, 2), (1, 3, 2, 1)], 3),
            ([(1, 1, 0, 1)], 2),
        ]:
            with self.assertRaises(ValueError):
                validate_host_edits(64, 66560, edits, size)
