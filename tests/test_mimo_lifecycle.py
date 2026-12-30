# SPDX-License-Identifier: Apache-2.0
from threading import Thread
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from vllm_fl.dispatch.backends.flaggems.impl import mimo_public as provider
from vllm_fl.models.mimo_v2 import lifetime


class Loader:
    @classmethod
    def load_by_key_path(cls, fn):
        return SimpleNamespace(**{lifetime.residual3._NAME: fn})


class TestLifecycle(TestCase):
    def test_no_retry_lifetime(self):
        from contextlib import contextmanager

        events = []

        @contextmanager
        def single():
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")

        @lifetime.during_submission
        def run(worker):
            events.append("write")
            raise ArithmeticError("post write")

        worker = SimpleNamespace(_mimo_bindings=lifetime.ModelBindings())
        with patch(
            "vllm_fl.dispatch.get_default_manager",
            return_value=SimpleNamespace(single_submission=single),
        ):
            with self.assertRaises(ArithmeticError):
                run(worker)
            worker._mimo_bindings.close()
            worker._mimo_bindings = None
            with self.assertRaises(ArithmeticError):
                run(worker)
        self.assertEqual(events, ["enter", "write", "exit", "write"])

    def test_cold_failure(self):
        original = vars(Loader)["load_by_key_path"]
        b = lifetime.ModelBindings()
        with self.assertRaises(ArithmeticError), b.compiling(Loader):
            raise ArithmeticError("compile")
        self.assertIs(original, vars(Loader)["load_by_key_path"])
        with self.assertRaises(RuntimeError):
            b.finish(None)
        b.close()

    def test_worker_scope(self):
        original = vars(Loader)["load_by_key_path"]
        b = lifetime.ModelBindings()
        other = SimpleNamespace(inductor_meta={})
        ours = SimpleNamespace(inductor_meta={})
        calls = []

        def bind(obj, config):
            self.assertIs(obj, ours)
            calls.append("bound")
            return lambda: calls.append("closed")

        with b.compiling(Loader):
            thread = Thread(target=Loader.load_by_key_path, args=(other,))
            thread.start()
            thread.join()
            Loader.load_by_key_path(ours)
            Loader.load_by_key_path(ours)
        self.assertIs(original, vars(Loader)["load_by_key_path"])
        with patch.object(lifetime.residual3, "matches", return_value=True):
            b.finish(None, bind)
            b.finish(None, bind)
        b.close()
        b.close()
        self.assertEqual(calls, ["bound", "closed"])

    def test_provider_exception_no_retry(self):
        launches = []

        def raise_after_launch(*args, **kwargs):
            launches.append(1)
            raise ArithmeticError("launch")

        with (
            patch.object(provider, "_available", return_value=True),
            patch.object(provider, "_lookup", return_value=raise_after_launch),
        ):
            fn = provider._provider("mimo_merge_out")
            self.assertTrue(fn._is_available())
            with self.assertRaises(ArithmeticError):
                fn(None, None, None)
        self.assertEqual(launches, [1])

    def test_no_duplicate_fallback(self):
        registry = SimpleNamespace(register_impl=self.fail)
        provider.register_mimo(registry, lambda _: False)
        fn = provider._provider("mimo_d16")
        with self.assertRaises(RuntimeError):
            fn((1, 1, 16))

    def test_multiple_modules_rejected(self):
        b = lifetime.ModelBindings()
        with b.compiling(Loader):
            for _ in range(2):
                Loader.load_by_key_path(SimpleNamespace(inductor_meta={}))
        with (
            patch.object(lifetime.residual3, "matches", return_value=True),
            self.assertRaises(RuntimeError),
        ):
            b.finish(None, self.fail)
        b.close()

    def test_model_provider_uses_public_namespace(self):
        import flag_gems
        from flaggems_vllm.models import mimo_v2_6

        if flag_gems.vendor_name == "metax":
            self.assertFalse(provider._MODEL_OPS.difference(mimo_v2_6.__all__))
        for name in provider._MODEL_OPS:
            with self.subTest(name=name):
                self.assertIs(provider._lookup(name), getattr(mimo_v2_6, name, None))
                if name in mimo_v2_6.__all__:
                    self.assertTrue(callable(provider._lookup(name)))

    def test_audio_binding(self):
        from flag_gems.ops import bmm

        self.assertIs(provider._lookup("mimo_audio_bmm"), bmm)
        self.assertNotIn("mimo_audio_bmm", provider._MODEL_OPS)
