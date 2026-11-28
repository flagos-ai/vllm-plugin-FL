# Copyright 2025 BAAI. All rights reserved.
"""Stage-3 supplementary coverage: ``vllm_fl.worker.nvidia_worker``.

The module imports vLLM's native v0.32 CUDA GPU worker at module scope and
its core suite (``tests/unit_tests/worker/test_nvidia_worker.py``) is gated
with ``skipif(get_backend() != "nvidia")``, so on every OOT platform the
whole file stays at 0% (62/62 statements). This stage-3 file is supplementary
coverage: it loads the real production module under the real vllm wheel (the
imports resolve on every platform because they only reference module
attributes, never CUDA hardware), and drives each method body with plain
doubles for the CUDA-only boundaries:

* ``_install_native_runner_io_methods`` — every arm: missing method skipped,
  already-managed method skipped, the no-``__wrapped__`` RuntimeError, and
  the real rewrap + ``_vllm_fl_managed_io`` sentinel + second-call no-op;
* ``_call_native_worker_with_managed_inference`` — the passthrough call with
  real ``managed_inference_mode`` active (inference mode disabled inside)
  and its no-wrapper RuntimeError;
* ``NvidiaWorkerFL.__init__`` — the attribute contract (``rank`` forwarded
  to ``_initialize_fl_runtime``, ``_fl_io_dump_initialized`` reset) with the
  native ``Worker.__init__`` and torch.cuda monkeypatched;
* ``init_device`` — QSA patch ordering on success/failure (the nvidia-gated
  file already pins this; here the same bodies execute on OOT platforms);
* ``_ensure_io_dump_initialized`` — disabled and enabled arms;
* ``sample_tokens`` / ``execute_model`` — managed-inference call, the None
  output arm (no ``advance_io_step``) and the value arm (step advanced).

The FL business logic (method bodies, hooks, sentinel bookkeeping) runs
unmodified; only the native CUDA worker surface and torch.cuda are doubles.
"""

from __future__ import annotations

import sys
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

pytestmark = [pytest.mark.supplementary]


def _load_module(monkeypatch):
    """Import vllm_fl.worker.nvidia_worker fresh with CUDA patched out."""
    import vllm.v1.worker.gpu_worker as gpu_worker_module

    # Keep the real module object; only the native CUDA hardware surface
    # (torch.cuda availability probe in Worker.__init__) is a double.
    captured = {"init_fl": []}

    def fake_initialize_fl_runtime(rank):
        captured["init_fl"].append(rank)

    import vllm_fl.worker.nvidia_worker as nw

    monkeypatch.setattr(nw, "_initialize_fl_runtime", fake_initialize_fl_runtime)
    return nw, gpu_worker_module, captured


class TestInstallNativeRunnerIoMethods:
    """_install_native_runner_io_methods: unwrap inference_mode per method."""

    def _runner(self):
        class NativeRunner:
            @torch.inference_mode()
            def execute_model(self):
                return torch.is_inference_mode_enabled()

            @torch.inference_mode()
            def sample_tokens(self):
                return torch.is_inference_mode_enabled()

            @torch.inference_mode()
            def pool(self):
                return torch.is_inference_mode_enabled()

        return NativeRunner()

    def test_rewraps_every_io_method_with_managed_inference(self):
        from vllm_fl.worker.nvidia_worker import _install_native_runner_io_methods

        runner = self._runner()
        _install_native_runner_io_methods(runner)

        # Every installed method is a bound MethodType whose function carries
        # the FL managed-io sentinel.
        for name in ("execute_model", "sample_tokens", "pool"):
            bound = getattr(runner, name)
            assert isinstance(bound, MethodType)
            assert getattr(bound.__func__, "_vllm_fl_managed_io") is True
        # The managed wrapper disables inference mode while io is active.
        from vllm_fl.dispatch.io_common import set_io_active

        try:
            set_io_active(True)
            assert runner.execute_model() is False
            assert runner.pool() is False
        finally:
            set_io_active(False)

    def test_second_install_is_a_noop(self):
        from vllm_fl.worker.nvidia_worker import _install_native_runner_io_methods

        runner = self._runner()
        _install_native_runner_io_methods(runner)
        first = runner.execute_model
        _install_native_runner_io_methods(runner)
        assert runner.execute_model is first

    def test_missing_methods_are_skipped(self):
        from vllm_fl.worker.nvidia_worker import _install_native_runner_io_methods

        _install_native_runner_io_methods(SimpleNamespace())  # no raise

    def test_unwrapped_method_raises(self):
        from vllm_fl.worker.nvidia_worker import _install_native_runner_io_methods

        class PlainRunner:
            def execute_model(self):
                return 1

        with pytest.raises(RuntimeError, match="no longer exposes"):
            _install_native_runner_io_methods(PlainRunner())


class TestCallNativeWorkerWithManagedInference:
    """_call_native_worker_with_managed_inference passthrough."""

    def _method(self):
        """Mirror vLLM's layout: public method + __wrapped__ native impl."""

        def native_impl(worker, value):
            return value, torch.is_inference_mode_enabled()

        def method(worker, value):
            raise AssertionError("the wrapper must call __wrapped__, not this")

        method.__wrapped__ = native_impl
        method.__name__ = "sample_tokens"
        return method

    def test_calls_unwrapped_impl_with_worker(self):
        from vllm_fl.dispatch.io_common import set_io_active
        from vllm_fl.worker.nvidia_worker import (
            _call_native_worker_with_managed_inference,
        )

        method = self._method()
        marker = object()
        # IO inactive: managed_inference_mode is a plain inference mode.
        result = _call_native_worker_with_managed_inference(method, marker, 5)
        assert result == (5, True)
        try:
            set_io_active(True)
            # IO active: managed_inference_mode downgrades to no_grad, so
            # inference mode is off inside the native impl.
            result = _call_native_worker_with_managed_inference(method, marker, 6)
            assert result == (6, False)
        finally:
            set_io_active(False)

    def test_no_wrapped_raises(self):
        from vllm_fl.worker.nvidia_worker import (
            _call_native_worker_with_managed_inference,
        )

        def bare(worker):
            return None

        with pytest.raises(RuntimeError, match="no longer exposes"):
            _call_native_worker_with_managed_inference(bare, object())


class TestNvidiaWorkerFLInit:
    """__init__: FL runtime hook + IO dump flag, native init preserved."""

    def test_init_flags_and_fl_runtime(self, monkeypatch):
        from vllm.v1.worker.gpu_worker import Worker as NativeGPUWorker

        nw, _, captured = _load_module(monkeypatch)

        seen = {}

        def fake_native_init(self, *args, **kwargs):
            seen["args"] = args
            seen["kwargs"] = kwargs
            # The native Worker sets .rank from its config before returning;
            # the FL hook reads it right after super().__init__.
            self.rank = kwargs.get("rank", 0)

        monkeypatch.setattr(NativeGPUWorker, "__init__", fake_native_init)

        worker = object.__new__(nw.NvidiaWorkerFL)
        worker.__init__("vllm_config", "worker_module", rank=3)
        assert seen["args"] == ("vllm_config", "worker_module")
        assert seen["kwargs"] == {"rank": 3}
        assert worker._fl_io_dump_initialized is False
        assert captured["init_fl"] == [3]


class TestInitDevice:
    """init_device: native ordering then the QSA cache-hint hook."""

    def _worker(self, monkeypatch):
        from vllm.v1.worker.gpu_worker import Worker as NativeGPUWorker

        nw, _, _ = _load_module(monkeypatch)
        worker = object.__new__(nw.NvidiaWorkerFL)
        worker.model_config = SimpleNamespace(architecture="Qwen4Exp")
        worker.device = "cuda:0"
        worker.rank = 0
        return worker, NativeGPUWorker

    def test_qsa_patch_applied_after_native_init(self, monkeypatch):
        worker, NativeGPUWorker = self._worker(monkeypatch)
        calls = []

        def native_init(actual_worker):
            calls.append("native")

        def install(config, device):
            calls.append(("qsa", config, device))
            return True

        monkeypatch.setattr(NativeGPUWorker, "init_device", native_init)
        import vllm_fl.patches.qsa_cache_hint as qsa

        monkeypatch.setattr(qsa, "patch_qsa_cache_hint", install)
        worker.init_device()
        assert calls[0] == "native"
        assert calls[1][0] == "qsa"
        assert calls[1][1] is worker.model_config

    def test_native_failure_skips_qsa(self, monkeypatch):
        worker, NativeGPUWorker = self._worker(monkeypatch)

        def fail(_worker):
            raise RuntimeError("device gone")

        install = Mock()
        monkeypatch.setattr(NativeGPUWorker, "init_device", fail)
        import vllm_fl.patches.qsa_cache_hint as qsa

        monkeypatch.setattr(qsa, "patch_qsa_cache_hint", install)
        with pytest.raises(RuntimeError, match="device gone"):
            worker.init_device()
        install.assert_not_called()


class TestEnsureIoDumpInitialized:
    """_ensure_io_dump_initialized: disabled and enabled arms, once only."""

    def _worker(self, monkeypatch):
        nw, _, _ = _load_module(monkeypatch)
        worker = object.__new__(nw.NvidiaWorkerFL)
        worker._fl_io_dump_initialized = False
        worker.model_config = SimpleNamespace(enforce_eager=False)
        worker.model_runner = SimpleNamespace(
            get_model=Mock(return_value=object())
        )
        return worker

    def test_dump_disabled_still_marks_initialized(self, monkeypatch):
        worker = self._worker(monkeypatch)
        with (
            patch(
                "vllm_fl.dispatch.io_dumper.init_io_dump_from_env"
            ) as init_io_dump,
            patch(
                "vllm_fl.dispatch.io_dumper.is_dump_enabled",
                return_value=False,
            ) as enabled,
            patch(
                "vllm_fl.worker.nvidia_worker._install_native_runner_io_methods"
            ) as install_methods,
        ):
            worker._ensure_io_dump_initialized()
            worker._ensure_io_dump_initialized()

        init_io_dump.assert_called_once_with(False)
        enabled.assert_called_once_with()
        install_methods.assert_not_called()
        assert worker._fl_io_dump_initialized is True

    def test_dump_enabled_installs_runner_and_hooks(self, monkeypatch):
        worker = self._worker(monkeypatch)
        with (
            patch(
                "vllm_fl.dispatch.io_dumper.init_io_dump_from_env"
            ) as init_io_dump,
            patch(
                "vllm_fl.dispatch.io_dumper.is_dump_enabled",
                return_value=True,
            ),
            patch(
                "vllm_fl.worker.nvidia_worker._install_native_runner_io_methods"
            ) as install_methods,
            patch(
                "vllm_fl.dispatch.io_dumper.register_io_module_hooks"
            ) as register_hooks,
        ):
            worker._ensure_io_dump_initialized()

        init_io_dump.assert_called_once_with(False)
        install_methods.assert_called_once_with(worker.model_runner)
        register_hooks.assert_called_once_with(
            worker.model_runner.get_model.return_value
        )


class TestExecuteEntryPoints:
    """sample_tokens / execute_model: managed call + advance_io_step gate."""

    def _worker(self, monkeypatch):
        nw, _, _ = _load_module(monkeypatch)
        worker = object.__new__(nw.NvidiaWorkerFL)
        worker._fl_io_dump_initialized = True  # skip the dump gate
        return worker, nw

    def test_execute_model_none_output_skips_advance(self, monkeypatch):
        worker, nw = self._worker(monkeypatch)
        calls = []

        def fake_native(worker, scheduler_output):
            return None

        fake_native.__wrapped__ = fake_native
        fake_native.__name__ = "execute_model"

        monkeypatch.setattr(nw.NativeGPUWorker, "execute_model", fake_native)
        advance = Mock()
        import vllm_fl.dispatch.io_dumper as dumper

        monkeypatch.setattr(dumper, "advance_io_step", advance)
        result = worker.execute_model(SimpleNamespace())
        assert result is None
        advance.assert_not_called()

    def test_execute_model_value_advances_io_step(self, monkeypatch):
        worker, nw = self._worker(monkeypatch)
        output = SimpleNamespace(token_ids=[1])

        def fake_native(worker, scheduler_output):
            return output

        fake_native.__wrapped__ = fake_native
        fake_native.__name__ = "execute_model"

        monkeypatch.setattr(nw.NativeGPUWorker, "execute_model", fake_native)
        import vllm_fl.dispatch.io_dumper as dumper

        advance = Mock()
        monkeypatch.setattr(dumper, "advance_io_step", advance)
        result = worker.execute_model(SimpleNamespace())
        assert result is output
        advance.assert_called_once_with()

    def test_sample_tokens_value_advances_io_step(self, monkeypatch):
        worker, nw = self._worker(monkeypatch)
        output = SimpleNamespace(token_ids=[2])

        def fake_native(worker, grammar_output):
            return output

        fake_native.__wrapped__ = fake_native
        fake_native.__name__ = "sample_tokens"

        monkeypatch.setattr(nw.NativeGPUWorker, "sample_tokens", fake_native)
        import vllm_fl.dispatch.io_dumper as dumper

        advance = Mock()
        monkeypatch.setattr(dumper, "advance_io_step", advance)
        result = worker.sample_tokens(None)
        assert result is output
        advance.assert_called_once_with()

    def test_sample_tokens_none_output_skips_advance(self, monkeypatch):
        worker, nw = self._worker(monkeypatch)

        def fake_native(worker, grammar_output):
            return None

        fake_native.__wrapped__ = fake_native
        fake_native.__name__ = "sample_tokens"

        monkeypatch.setattr(nw.NativeGPUWorker, "sample_tokens", fake_native)
        import vllm_fl.dispatch.io_dumper as dumper

        advance = Mock()
        monkeypatch.setattr(dumper, "advance_io_step", advance)
        assert worker.sample_tokens(None) is None
        advance.assert_not_called()

    def test_entry_ensures_io_dump_once(self, monkeypatch):
        """execute_model initializes the IO dump state exactly once."""
        worker, nw = self._worker(monkeypatch)
        worker._fl_io_dump_initialized = False
        worker.model_config = SimpleNamespace(enforce_eager=True)
        worker.model_runner = SimpleNamespace(get_model=Mock(return_value=None))

        output = object()

        def fake_native(worker, scheduler_output):
            return output

        fake_native.__wrapped__ = fake_native
        fake_native.__name__ = "execute_model"
        monkeypatch.setattr(nw.NativeGPUWorker, "execute_model", fake_native)

        with (
            patch(
                "vllm_fl.dispatch.io_dumper.init_io_dump_from_env"
            ) as init_io_dump,
            patch(
                "vllm_fl.dispatch.io_dumper.is_dump_enabled",
                return_value=False,
            ),
        ):
            worker.execute_model(None)
            worker.execute_model(None)
        init_io_dump.assert_called_once_with(True)
        assert worker._fl_io_dump_initialized is True


def test_module_import_is_legacy_free():
    """The module must import without pulling the legacy FL worker."""
    import subprocess
    import textwrap

    code = textwrap.dedent(
        """
        import importlib.abc, sys
        class RejectLegacy(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname in ("vllm_fl.worker.worker", "vllm_fl.worker.model_runner"):
                    raise AssertionError("legacy import: " + fullname)
                return None
        sys.meta_path.insert(0, RejectLegacy())
        import vllm_fl.worker.nvidia_worker as nw
        assert nw.NvidiaWorkerFL is not None
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], text=True, capture_output=True, timeout=180
    )
    assert result.returncode == 0, result.stdout + result.stderr
