# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: nvidia_worker IO-method installation.

``vllm_fl/worker/nvidia_worker.py`` (62 missing) wraps the native NVIDIA
worker's execution entry points. The wrapper-installation helpers are
pure method-object surgery: unwrap ``__wrapped__``, rewrap with
``managed_inference_mode``, tag, and bind — driven with plain functions
carrying the same wrapper shape as the native runners.
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.supplementary]

nw_mod = pytest.importorskip("vllm_fl.worker.nvidia_worker")

import vllm_fl.worker.nvidia_worker as nw


def _wrapped_native(calls):
    """A function shaped like the native runners' decorated entry points."""

    def native_impl(*args, **kwargs):
        calls.append(("native", args, kwargs))
        return "native-result"

    return native_impl


class TestInstallNativeRunnerIoMethodsStage4:
    def test_all_three_methods_rewrapped_and_tagged(self):
        from vllm_fl.dispatch.io_common import managed_inference_mode

        calls = []
        runner = Mock()

        def _native_shaped(calls):
            # mimic the native runners: entry points already carry the
            # inference-mode wrapper with __wrapped__ pointing at the body
            def body(*args, **kwargs):
                calls.append(("native", args, kwargs))
                return "native-result"

            return managed_inference_mode()(body)

        for name in nw._NATIVE_RUNNER_IO_METHODS:
            setattr(runner, name, _native_shaped(calls))
        nw._install_native_runner_io_methods(runner)
        for name in nw._NATIVE_RUNNER_IO_METHODS:
            managed = getattr(runner, name)
            assert getattr(managed, "_vllm_fl_managed_io", False)
        # calling a managed method still runs the native body
        assert runner.execute_model() == "native-result"
        assert calls and calls[0][0] == "native"

    def test_already_managed_methods_skipped(self):
        calls = []
        runner = Mock()
        for name in nw._NATIVE_RUNNER_IO_METHODS:
            fn = _wrapped_native(calls)
            fn._vllm_fl_managed_io = True
            setattr(runner, name, fn)
        nw._install_native_runner_io_methods(runner)
        assert calls == []  # nothing executed; nothing replaced

    def test_missing_methods_skipped(self):
        runner = Mock(spec=[])
        nw._install_native_runner_io_methods(runner)  # no attrs: no-op

    def test_unwrapped_method_raises(self):
        runner = Mock()
        runner.execute_model = lambda: None  # plain function, no __wrapped__
        runner.sample_tokens = lambda g: None
        runner.pool = lambda: None
        with pytest.raises(RuntimeError, match="no longer exposes"):
            nw._install_native_runner_io_methods(runner)


class TestCallNativeWithManagedInferenceStage4:
    def test_delegates_through_wrapper(self):
        calls = []

        def native_impl(worker, *args, **kwargs):
            calls.append((worker, args, kwargs))
            return "ok"

        # emulate the decorated method: __wrapped__ points at the native body
        managed = nw.managed_inference_mode()(native_impl)
        managed.__wrapped__ = native_impl
        worker = object()
        result = nw._call_native_worker_with_managed_inference(managed, worker, 1, k=2)
        assert result == "ok"
        assert calls == [(worker, (1,), {"k": 2})]

    def test_missing_wrapper_raises(self):
        def bare(worker):
            return None

        with pytest.raises(RuntimeError, match="no longer exposes"):
            nw._call_native_worker_with_managed_inference(bare, object())


class TestNvidiaWorkerFLShapeStage4:
    def test_class_inherits_native_worker(self):
        from vllm.v1.worker.gpu_worker import Worker

        assert issubclass(nw.NvidiaWorkerFL, Worker)

    def test_native_io_method_names_constant(self):
        assert set(nw._NATIVE_RUNNER_IO_METHODS) == {
            "execute_model",
            "sample_tokens",
            "pool",
        }
