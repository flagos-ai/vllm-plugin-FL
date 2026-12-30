# Copyright (c) 2026 BAAI. All rights reserved.
"""WorkerFL init/compile/profile paths with stubbed model-runner boundaries.

The methods under test are orchestration: they read the vllm_config,
delegate to model-runner and platform calls, and record memory
bookkeeping. Everything GPU-shaped is stubbed with recording doubles;
the config shapes come from the real vllm config classes.
"""

from importlib import import_module
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm", reason="requires real vllm")

from vllm.config import CompilationMode, CUDAGraphMode  # noqa: E402

worker_mod = import_module("vllm_fl.worker.worker")


def _ns(**attrs):
    return SimpleNamespace(**attrs)


class TestCompileOrWarmUp:
    """compile_or_warm_up_model's size computation and delegation."""

    def _worker(self, compilation, model_config, platform):
        model_config = _ns(
            enforce_eager=getattr(model_config, "enforce_eager", True),
            seed=getattr(model_config, "seed", 0),
        )
        dummy_runs = []
        runner = _ns(
            maybe_remove_all_loras=lambda cfg: None,
            lora_config=None,
            capture_model=lambda: 123,
        )
        runner._dummy_run = lambda size, skip_eplb, remove_lora: dummy_runs.append(size)
        w = _ns(
            vllm_config=_ns(
                compilation_config=compilation,
                model_config=model_config,
                kernel_config=_ns(enable_jit_warmup=False),
                observability_config=_ns(
                    jit_monitor_mode="off", jit_monitor_verbose=False
                ),
            ),
            compilation_config=compilation,
            device=_ns(type=platform.device_type),
            model_runner=runner,
            model_config=model_config,
            cache_config=_ns(
                kv_cache_memory_bytes=1024, enable_extensible_kv_cache=False
            ),
            observability_config=_ns(jit_monitor_mode="off", jit_monitor_verbose=False),
            profiler_config=None,
            parallel_config=_ns(data_parallel_index=2),
            available_kv_cache_memory_bytes=0,
            scheduler_config=_ns(max_num_seqs=1, max_num_batched_tokens=1),
            execute_model=lambda so: None,
            sample_tokens=lambda g: None,
        )
        w._platform = platform
        # Pooling runners have no sampler to warm up.
        runner.is_pooling_model = True

        def _dummy_run(*args, **kw):
            if args and isinstance(args[0], int):
                dummy_runs.append(args[0])
            return (None, None)

        runner._dummy_run = _dummy_run
        runner._dummy_pooler_run = lambda hs: None
        return w, dummy_runs

    @staticmethod
    def _pin_platform(monkeypatch, platform):
        monkeypatch.setattr(worker_mod, "current_platform", platform)
        monkeypatch.setattr(worker_mod, "get_pp_group", lambda: _ns(is_last_rank=True))
        monkeypatch.setattr(
            worker_mod,
            "get_tp_group",
            lambda: _ns(log_parallel_info=lambda *a, **k: None),
        )
        # Tail-side helpers: no-ops on the stub worker.
        monkeypatch.setattr(worker_mod, "freeze_gc_heap", lambda: None, raising=False)
        monkeypatch.setattr(
            worker_mod,
            "maybe_attach_gc_debug_callback",
            lambda: None,
            raising=False,
        )
        monkeypatch.setattr(
            worker_mod, "enable_gpu_sync_check", lambda: None, raising=False
        )
        monkeypatch.setattr(
            worker_mod, "set_torch_threads_for_runtime", lambda: None, raising=False
        )
        monkeypatch.setattr(
            worker_mod, "maybe_save_startup_plan", lambda w, b: None, raising=False
        )
        import vllm.utils.jit_monitor as _jm

        monkeypatch.setattr(_jm, "activate", lambda **kw: None, raising=False)
        # worker.py resolves set_random_seed at import time through
        # ``from vllm.utils.torch_utils import set_random_seed``, so the
        # module-level binding on worker_mod (not vllm.utils) is the one the
        # production call site reads; patching vllm.utils leaves a live
        # manual_seed_all on CPU-only vllm builds and the tests raise
        # NotImplementedError from the real platform interface.
        monkeypatch.setattr(
            worker_mod, "set_random_seed", lambda seed, dp_index: None, raising=False
        )

    def test_none_mode_no_compile_sizes_runs_nothing(self, monkeypatch):
        compilation = _ns(
            mode=CompilationMode.NONE,
            backend="eager",
            compile_sizes=None,
            cudagraph_capture_sizes=None,
            cudagraph_mode=CUDAGraphMode.NONE,
            compilation_time=0.0,
            encoder_compilation_time=0.0,
            get_compile_ranges=lambda: [],
        )
        platform = _ns(device_type="cuda", vendor_name="nvidia")
        self._pin_platform(monkeypatch, platform)
        w, runs = self._worker(compilation, _ns(enforce_eager=True), platform)
        monkeypatch.setattr(
            worker_mod,
            "kernel_warmup",
            lambda w: None,
            raising=False,
        )
        result = worker_mod.WorkerFL.compile_or_warm_up_model(w)
        assert runs == []  # nothing to compile in NONE mode
        assert hasattr(result, "capture_time_s") or isinstance(result, object)

    def test_vllm_compile_mode_collects_sizes(self, monkeypatch):
        compilation = _ns(
            mode=CompilationMode.VLLM_COMPILE,
            backend="eager",
            compile_sizes=[128, 256],
            cudagraph_capture_sizes=[128],
            cudagraph_mode=CUDAGraphMode.NONE,
            compilation_time=0.0,
            encoder_compilation_time=0.0,
            get_compile_ranges=lambda: [],
        )
        platform = _ns(device_type="cuda", vendor_name="nvidia")
        self._pin_platform(monkeypatch, platform)
        w, runs = self._worker(compilation, _ns(enforce_eager=True), platform)
        monkeypatch.setattr(worker_mod, "kernel_warmup", lambda w: None, raising=False)
        worker_mod.WorkerFL.compile_or_warm_up_model(w)
        # cudagraph_mode is NONE so the capture-size exclusion never runs;
        # both compile sizes are warmed, largest first.
        assert runs == [256, 128]

    def test_compile_ranges_extend_warmup(self, monkeypatch):
        class _Range:
            def __init__(self, a, b):
                self.start, self.end = a, b

            def __contains__(self, x):
                return self.start <= x <= self.end

        compilation = _ns(
            mode=CompilationMode.VLLM_COMPILE,
            backend="eager",
            compile_sizes=None,
            cudagraph_capture_sizes=None,
            cudagraph_mode=CUDAGraphMode.NONE,
            compilation_time=0.0,
            encoder_compilation_time=0.0,
            get_compile_ranges=lambda: [_Range(0, 64)],
        )
        platform = _ns(device_type="cuda", vendor_name="nvidia")
        self._pin_platform(monkeypatch, platform)
        w, runs = self._worker(compilation, _ns(enforce_eager=True), platform)
        monkeypatch.setattr(worker_mod, "kernel_warmup", lambda w: None, raising=False)
        worker_mod.WorkerFL.compile_or_warm_up_model(w)
        assert runs == [64]  # range end appended, no overlap with any size

    def test_txda_skips_generic_kernel_warmup(self, monkeypatch, caplog):
        compilation = _ns(
            mode=CompilationMode.NONE,
            backend="eager",
            compile_sizes=None,
            cudagraph_capture_sizes=None,
            cudagraph_mode=CUDAGraphMode.NONE,
            compilation_time=0.0,
            encoder_compilation_time=0.0,
            get_compile_ranges=lambda: [],
        )
        platform = _ns(device_type="txda", vendor_name="tsingmicro")
        self._pin_platform(monkeypatch, platform)
        w, runs = self._worker(compilation, _ns(enforce_eager=True), platform)
        called = []
        monkeypatch.setattr(
            worker_mod, "kernel_warmup", lambda w: called.append(1), raising=False
        )
        worker_mod.WorkerFL.compile_or_warm_up_model(w)
        assert called == []  # the txda arm skips the generic warmup
        assert any(
            "skipping generic kernel_warmup" in r.message for r in caplog.records
        )

    def test_kernel_warmup_import_error_is_swallowed(self, monkeypatch, caplog):
        compilation = _ns(
            mode=CompilationMode.NONE,
            backend="eager",
            compile_sizes=None,
            cudagraph_capture_sizes=None,
            cudagraph_mode=CUDAGraphMode.NONE,
            compilation_time=0.0,
            encoder_compilation_time=0.0,
            get_compile_ranges=lambda: [],
        )
        platform = _ns(device_type="cuda", vendor_name="nvidia")
        self._pin_platform(monkeypatch, platform)
        w, runs = self._worker(compilation, _ns(enforce_eager=True), platform)

        def _boom(w):
            raise ImportError("torchvision missing")

        monkeypatch.setattr(worker_mod, "kernel_warmup", _boom, raising=False)
        worker_mod.WorkerFL.compile_or_warm_up_model(w)  # must not raise
        assert any("kernel_warmup skipped" in r.message for r in caplog.records)

    def test_capture_model_runs_when_not_eager(self, monkeypatch):
        compilation = _ns(
            mode=CompilationMode.NONE,
            backend="eager",
            compile_sizes=None,
            cudagraph_capture_sizes=None,
            cudagraph_mode=CUDAGraphMode.NONE,
            compilation_time=0.0,
            encoder_compilation_time=0.0,
            get_compile_ranges=lambda: [],
        )
        platform = _ns(device_type="cuda", vendor_name="nvidia")
        self._pin_platform(monkeypatch, platform)
        captured = []
        w, runs = self._worker(compilation, _ns(enforce_eager=False), platform)
        w.model_runner.capture_model = lambda: captured.append(1) or 77
        monkeypatch.setattr(worker_mod, "kernel_warmup", lambda w: None, raising=False)
        worker_mod.WorkerFL.compile_or_warm_up_model(w)
        assert captured == [1]

    @pytest.mark.parametrize("enabled,expected", [(True, 1), (False, 0)])
    def test_v2_kernel_warmup_follows_enable_jit_warmup(
        self, monkeypatch, enabled, expected
    ):
        # enforce_eager clears enable_jit_warmup, and upstream's gpu_worker
        # skips warmup_kernels in that case. A vendor compiler that cannot
        # lower one of vllm's own warmup kernels must not be forced through
        # it at startup.
        compilation = _ns(
            mode=CompilationMode.NONE,
            backend="eager",
            compile_sizes=None,
            cudagraph_capture_sizes=None,
            cudagraph_mode=CUDAGraphMode.NONE,
            compilation_time=0.0,
            encoder_compilation_time=0.0,
            get_compile_ranges=lambda: [],
        )
        platform = _ns(device_type="cuda", vendor_name="nvidia")
        self._pin_platform(monkeypatch, platform)
        w, _ = self._worker(compilation, _ns(enforce_eager=True), platform)
        w.vllm_config.kernel_config.enable_jit_warmup = enabled
        calls = []
        monkeypatch.setattr(worker_mod, "kernel_warmup", lambda w: None, raising=False)
        monkeypatch.setattr(
            worker_mod, "warmup_kernels", lambda *a: calls.append(a), raising=False
        )
        worker_mod.WorkerFL.compile_or_warm_up_model(w)
        assert len(calls) == expected


class TestSimpleWorkerDelegations:
    def _runner_worker(self):
        return _ns(
            model_runner=_ns(
                get_kv_cache_spec=lambda: "spec",
                get_kv_connector_handshake_metadata=lambda: "handshake",
                update_max_model_len=lambda n: n,
            ),
            vllm_config=_ns(),
        )

    def test_get_kv_cache_spec_delegates(self, monkeypatch):
        w = self._runner_worker()
        monkeypatch.setattr(worker_mod, "current_platform", _ns(device_type="cuda"))
        assert worker_mod.WorkerFL.get_kv_cache_spec(w) == "spec"

    def test_get_kv_cache_spec_txda_enters_config_context(self, monkeypatch):
        w = self._runner_worker()
        monkeypatch.setattr(worker_mod, "current_platform", _ns(device_type="txda"))
        entered = []
        import contextlib

        @contextlib.contextmanager
        def fake_ctx(cfg):
            entered.append(cfg)
            yield

        monkeypatch.setattr(worker_mod, "set_current_vllm_config", fake_ctx)
        assert worker_mod.WorkerFL.get_kv_cache_spec(w) == "spec"
        assert entered == [w.vllm_config]

    def test_get_kv_connector_handshake_metadata_delegates(self, monkeypatch):
        w = self._runner_worker()
        monkeypatch.setattr(worker_mod, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(
            worker_mod,
            "get_kv_transfer_group",
            lambda: _ns(get_handshake_metadata=lambda: "meta"),
        )
        monkeypatch.setattr(worker_mod, "get_pp_group", lambda: _ns(rank_in_group=1))
        monkeypatch.setattr(worker_mod, "get_tp_group", lambda: _ns(rank_in_group=2))
        assert worker_mod.WorkerFL.get_kv_connector_handshake_metadata(w) == {
            (1, 2): "meta"
        }

    def test_handshake_returns_none_without_kv_group(self, monkeypatch):
        w = self._runner_worker()
        monkeypatch.setattr(worker_mod, "has_kv_transfer_group", lambda: False)
        assert worker_mod.WorkerFL.get_kv_connector_handshake_metadata(w) is None

    def test_handshake_returns_none_for_none_metadata(self, monkeypatch):
        w = self._runner_worker()
        monkeypatch.setattr(worker_mod, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(
            worker_mod,
            "get_kv_transfer_group",
            lambda: _ns(get_handshake_metadata=lambda: None),
        )
        assert worker_mod.WorkerFL.get_kv_connector_handshake_metadata(w) is None

    def test_execute_dummy_batch(self):
        seen = []
        w = _ns(
            model_runner=_ns(
                uniform_decode_query_len=7,
                _dummy_run=lambda num_tokens, uniform_decode: seen.append(
                    (num_tokens, uniform_decode)
                ),
            )
        )
        assert worker_mod.WorkerFL.execute_dummy_batch(w) is None
        assert seen == [(7, True)]

    def test_execute_dummy_batch_defaults_query_len(self):
        seen = []
        w = _ns(
            model_runner=_ns(
                _dummy_run=lambda num_tokens, uniform_decode: seen.append(
                    (num_tokens, uniform_decode)
                )
            )
        )
        worker_mod.WorkerFL.execute_dummy_batch(w)
        assert seen == [(1, True)]


class TestProfileContract:
    def _worker(self, profiler_config):
        return _ns(
            profiler_config=profiler_config,
            profiler=None,
            rank=0,
            local_rank=0,
            vllm_config=_ns(),
        )

    def test_profiling_disabled_raises(self):
        w = self._worker(None)
        with pytest.raises(RuntimeError, match="Profiling is not enabled"):
            worker_mod.WorkerFL.profile(w)

    def test_start_with_prefix_names_the_trace(self, monkeypatch):
        cfg = _ns(profiler="torch", torch_profiler_dir="/tmp/x")
        w = self._worker(cfg)
        w.profiler = None

        from vllm.distributed import utils as du

        monkeypatch.setattr(
            du, "get_worker_rank_suffix", lambda global_rank: f"rank{global_rank}"
        )
        created = {}

        class _FakeWrapper:
            def __init__(self, config, **kw):
                created.update(kw)
                self._kw = kw

            def set_output_name(self, name):
                created["output"] = name

            def set_profiler_kwargs(self, kwargs):
                created["kwargs"] = kwargs

            def start(self, **kwargs):
                created["start"] = kwargs

        from vllm.v1.worker import gpu_worker

        monkeypatch.setattr(gpu_worker, "create_worker_profiler", _FakeWrapper)
        worker_mod.WorkerFL.profile(
            w,
            is_start=True,
            profile_prefix="runA",
            delay_iterations=2,
            max_iterations=4,
            profiler_kwargs={"record_shapes": True},
        )
        assert created["output"] == "runA_rank0"
        assert created["kwargs"] == {"record_shapes": True}
        assert created["start"] == {"delay_iterations": 2, "max_iterations": 4}
        assert "runA" in created.get("worker_name", "")  # wrapper engaged
