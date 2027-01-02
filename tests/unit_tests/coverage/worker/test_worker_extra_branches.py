# Copyright (c) 2026 BAAI. All rights reserved.
"""Deep CPU branch coverage for ``vllm_fl.worker.worker``.

The branches exercised here were left uncovered by the existing suites:
the MUSA V2-runner compatibility shims (``_install_v2_runner_compat`` /
``_install_v2_dispatch_warmup``), ``WorkerFL.execute_model``'s
pipeline-parallel send/recv and pooling paths, ``annotate_profile``'s
trace-annotation buckets, the ``profile()`` lifecycle beyond the torch
wrapper, ``shutdown``, ``init_worker_distributed_environment``, the
scoped allocator window, ``load_model``'s vendor hooks, the TXDA
``determine_available_memory`` budget gates, and the remaining RPC
delegations.

Hosts with a real ``vllm`` wheel import the production module directly.
Hosts without one (the Windows measurement box) get the same treatment as
``test_scheduler_fl`` / ``test_runtime``: a module-scoped fixture installs
a minimal fabricated ``vllm`` tree into ``sys.modules`` and imports the
real worker source against it. Nothing is installed at collection time;
per-test stubs go through ``monkeypatch`` only.
"""

import contextlib
import enum
import logging
import sys
from datetime import timedelta
from types import MethodType, ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

# ---------------------------------------------------------------------------
# Fabricated vllm tree (only used when no real vllm wheel is installed)
# ---------------------------------------------------------------------------


class _LoggerAdapter:
    """vllm ``init_logger`` stand-in with the ``*_once`` extras."""

    def __init__(self, name):
        self._logger = logging.getLogger(name)

    def __getattr__(self, name):
        return getattr(self._logger, name)

    def info(self, *args, **kwargs):
        self._logger.info(*args, **kwargs)

    def warning(self, *args, **kwargs):
        self._logger.warning(*args, **kwargs)

    def error(self, *args, **kwargs):
        self._logger.error(*args, **kwargs)

    def debug(self, *args, **kwargs):
        self._logger.debug(*args, **kwargs)

    def exception(self, *args, **kwargs):
        self._logger.exception(*args, **kwargs)

    def info_once(self, *args, **kwargs):
        self._logger.info(*args, **kwargs)

    def warning_once(self, *args, **kwargs):
        self._logger.warning(*args, **kwargs)

    def error_once(self, *args, **kwargs):
        self._logger.error(*args, **kwargs)


class _FakeCUDAGraphMode(enum.Enum):
    NONE = "none"


class _FakeCompilationMode(enum.Enum):
    NONE = "none"
    VLLM_COMPILE = "vllm_compile"


class _FakeIntermediateTensors:
    def __init__(self, tensors):
        self.tensors = tensors


class _FakeWorkerBase:
    def __init__(self, *args, **kwargs):
        pass


class _FakeDeviceCapability:
    def __init__(self, major=0, minor=0):
        self.major = major
        self.minor = minor


def _fake_instrument(**kwargs):
    def decorator(fn):
        return fn

    return decorator


def _fake_memory_profiling(*args, **kwargs):
    @contextlib.contextmanager
    def _cm(*a, **k):
        yield SimpleNamespace(
            total_consumed=0,
            non_kv_cache_memory=0,
            transient_peak_headroom=0,
            after_profile=SimpleNamespace(free_memory=0),
        )

    return _cm()


class _FakeMemorySnapshot:
    def __init__(self, device=None):
        self.free_memory = 1
        self.total_memory = 2


def _fake_set_current_vllm_config(cfg):
    @contextlib.contextmanager
    def _cm(config=cfg):
        yield

    return _cm()


def _install_worker_vllm_tree():
    """Fabricate every vllm name ``vllm_fl.worker.worker`` imports."""
    entries: dict[str, ModuleType] = {}
    previous: dict[str, ModuleType | None] = {}

    def put(name, **attrs):
        if name not in previous:
            previous[name] = sys.modules.get(name)
        module = ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules[name] = module
        entries[name] = module
        parent_name, _, leaf = name.rpartition(".")
        if parent_name:
            parent = sys.modules.get(parent_name)
            if parent is not None:
                setattr(parent, leaf, module)
        return module

    put("vllm")
    put("vllm.logger", init_logger=lambda name: _LoggerAdapter(name))
    put("vllm.platforms", current_platform=SimpleNamespace())
    put(
        "vllm.config",
        CUDAGraphMode=_FakeCUDAGraphMode,
        VllmConfig=Any,
        set_current_vllm_config=_fake_set_current_vllm_config,
    )
    put("vllm.config.compilation", CompilationMode=_FakeCompilationMode)
    put(
        "vllm.envs",
        VLLM_FLOAT32_MATMUL_PRECISION="high",
        VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=False,
    )
    put("vllm.sequence", IntermediateTensors=_FakeIntermediateTensors)
    put("vllm.tasks", SupportedTask=Any)
    put("vllm.tracing", instrument=_fake_instrument)
    put("vllm.utils")
    put(
        "vllm.utils.gc_utils",
        freeze_gc_heap=lambda: None,
        maybe_attach_gc_debug_callback=lambda: None,
    )
    put(
        "vllm.utils.gpu_sync_debug",
        with_gpu_sync_check=lambda fn: fn,
        enable_gpu_sync_check=lambda: None,
    )
    put("vllm.utils.mem_constants", GiB_bytes=1024**3)
    put(
        "vllm.utils.mem_utils",
        MemorySnapshot=_FakeMemorySnapshot,
        format_gib=lambda value: str(value),
        memory_profiling=_fake_memory_profiling,
    )
    put(
        "vllm.utils.torch_utils",
        set_random_seed=lambda seed: None,
        set_torch_threads_for_runtime=lambda: None,
    )
    # apply_worker_symbols_032 targets
    put("vllm.model_executor")
    put("vllm.model_executor.layers")
    put("vllm.model_executor.layers.rotary_embedding")
    put("vllm.model_executor.models")
    put("vllm.model_executor.models.interfaces")
    put("vllm.v1")
    put(
        "vllm.v1.outputs",
        ModelRunnerOutput=type("ModelRunnerOutput", (), {}),
        AsyncModelRunnerOutput=type("AsyncModelRunnerOutput", (), {}),
        DraftTokenIds=type("DraftTokenIds", (), {}),
    )
    put("vllm.v1.worker")
    put("vllm.v1.worker.utils", request_memory=lambda *a, **k: None)
    # worker.py top-level imports
    put("vllm.device_allocator", get_mem_allocator_instance=lambda: None)
    put(
        "vllm.distributed",
        ensure_model_parallel_initialized=lambda *a, **k: None,
        init_distributed_environment=lambda *a, **k: None,
        set_custom_all_reduce=lambda *a, **k: None,
    )
    put(
        "vllm.distributed.ec_transfer",
        ensure_ec_transfer_initialized=lambda *a, **k: None,
        ensure_ec_transfer_shutdown=lambda: None,
    )
    put("vllm.distributed.eplb")
    put("vllm.distributed.eplb.eplb_utils", override_envs_for_eplb=lambda *a, **k: None)
    put(
        "vllm.distributed.kv_transfer",
        ensure_kv_transfer_initialized=lambda *a, **k: None,
        ensure_kv_transfer_shutdown=lambda: None,
        get_kv_transfer_group=lambda: None,
        has_kv_transfer_group=lambda: False,
    )
    put("vllm.distributed.kv_transfer.kv_connector")
    put("vllm.distributed.kv_transfer.kv_connector.v1")
    put(
        "vllm.distributed.kv_transfer.kv_connector.v1.base",
        KVConnectorHandshakeMetadata=Any,
    )
    # Deliberately without prepare_communication_buffer_for_model so the
    # ImportError fallback in worker.py executes.
    put(
        "vllm.distributed.parallel_state",
        Handle=Any,
        checkpoint_prepare_distributed_state=lambda: None,
        checkpoint_restore_distributed_state=lambda: None,
        get_pp_group=lambda: SimpleNamespace(),
        get_tp_group=lambda: SimpleNamespace(),
    )
    put(
        "vllm.distributed.weight_transfer",
        WeightTransferEngine=Any,
        WeightTransferEngineFactory=SimpleNamespace(),
    )
    put("vllm.lora.request", LoRARequest=Any)
    put("vllm.model_executor.model_loader", TensorizerLoader=SimpleNamespace())
    put("vllm.model_executor.warmup")
    put("vllm.model_executor.warmup.kernel_warmup", kernel_warmup=lambda worker: None)
    put("vllm.model_executor.determinism")
    put(
        "vllm.model_executor.determinism.batch_invariant",
        init_batch_invariance=lambda: None,
    )
    put("vllm.multimodal")
    put("vllm.multimodal.gpu_ipc_memory", reserve_mm_ipc_gpu_memory=lambda *a, **k: 0)
    put("vllm.profiler")
    put(
        "vllm.profiler.wrapper",
        CudaProfilerWrapper=type("_C", (), {}),
        ProtonProfilerWrapper=type("_P", (), {}),
        TorchProfilerWrapper=type("_T", (), {}),
    )
    put("vllm.v1.core")
    put("vllm.v1.core.sched")
    put("vllm.v1.core.sched.output", GrammarOutput=Any, SchedulerOutput=Any)
    put("vllm.v1.kv_cache_interface", KVCacheConfig=Any, KVCacheSpec=Any)
    put(
        "vllm.v1.utils",
        compute_iteration_details=lambda so: SimpleNamespace(),
        report_usage_stats=lambda cfg: None,
    )
    put("vllm.v1.worker.gpu")
    put("vllm.v1.worker.gpu.warmup", warmup_kernels=lambda *a, **k: None)
    put("vllm.v1.worker.gpu.buffer_utils", is_uva_available=lambda: True)

    def _dummy_run(self, *args, **kwargs):
        return None

    put(
        "vllm.v1.worker.gpu.model_runner",
        GPUModelRunner=type("GPUModelRunner", (), {"_dummy_run": _dummy_run}),
    )
    put("vllm.v1.worker.sentinel")
    put("vllm.v1.worker.sentinel.gpu_worker_sentinel", WorkerSentinel=Any)
    put(
        "vllm.v1.worker.startup_plan",
        maybe_apply_startup_plan=lambda worker: None,
        maybe_save_startup_plan=lambda worker, budget: None,
    )
    put("vllm.v1.worker.worker_base", CompilationTimes=Any, WorkerBase=_FakeWorkerBase)
    put("vllm.v1.worker.workspace", init_workspace_manager=lambda *a, **k: None)
    return entries, previous


@pytest.fixture(scope="module")
def worker_module():
    """Import ``vllm_fl.worker.worker`` on real-vllm and stub-vllm hosts."""
    import importlib.util

    try:
        real_vllm = importlib.util.find_spec("vllm") is not None
    except (ImportError, ValueError):
        real_vllm = False
    if real_vllm:
        import vllm_fl.worker.worker as module

        yield module
        return
    entries, previous = _install_worker_vllm_tree()
    try:
        import vllm_fl.worker.worker as module

        yield module
    finally:
        for name in entries:
            sys.modules.pop(name, None)
        for name, previous_obj in previous.items():
            if previous_obj is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous_obj


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ns(**attrs):
    return SimpleNamespace(**attrs)


def _fake_module(name, **attrs):
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _bind(worker, module, *names):
    """Bind WorkerFL methods onto a SimpleNamespace like a real instance."""
    for name in names:
        setattr(worker, name, MethodType(getattr(module.WorkerFL, name), worker))
    return worker


def _stub_platform(monkeypatch, module, **attrs):
    platform = SimpleNamespace(
        device_type="cuda",
        vendor_name="nvidia",
        is_cuda=lambda: False,
        is_cuda_alike=lambda: False,
        is_sleep_mode_available=lambda: False,
        is_xpu=lambda: False,
        is_cpu=lambda: False,
    )
    for key, value in attrs.items():
        setattr(platform, key, value)
    monkeypatch.setattr(module, "current_platform", platform)
    return platform


# ---------------------------------------------------------------------------
# _install_v2_runner_compat / _install_v2_dispatch_warmup
# ---------------------------------------------------------------------------


class TestV2RunnerCompat:
    """The MUSA adaptation of the upstream V2 runner internals."""

    def _protect_cuda_names(self, monkeypatch, module):
        missing = object()
        for cuda_name in module._CUDA_TO_MUSA_FOR_V2:
            current = getattr(torch.cuda, cuda_name, missing)
            if current is missing:
                monkeypatch.setattr(torch.cuda, cuda_name, None, raising=False)
            else:
                monkeypatch.setattr(torch.cuda, cuda_name, current, raising=False)

    def test_missing_musa_returns_early(self, worker_module, monkeypatch):
        monkeypatch.setattr(torch, "musa", None, raising=False)
        stream_before = torch.cuda.Stream
        worker_module._install_v2_runner_compat()
        assert torch.cuda.Stream is stream_before

    def test_cuda_available_returns_early(self, worker_module, monkeypatch):
        marker = object()
        monkeypatch.setattr(
            torch, "musa", SimpleNamespace(Stream=marker), raising=False
        )
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        stream_before = torch.cuda.Stream
        worker_module._install_v2_runner_compat()
        assert torch.cuda.Stream is stream_before

    def test_raising_cuda_stub_binds_musa_names(self, worker_module, monkeypatch):
        self._protect_cuda_names(monkeypatch, worker_module)
        stream_marker, event_marker = object(), object()
        musa = SimpleNamespace(
            Stream=stream_marker,
            Event=event_marker,
            synchronize=lambda: None,
            set_device=lambda device: None,
        )
        monkeypatch.setattr(torch, "musa", musa, raising=False)

        def _raising_is_available():
            raise RuntimeError("PyTorch was compiled without CUDA support")

        monkeypatch.setattr(torch.cuda, "is_available", _raising_is_available)

        buffer_utils = _fake_module(
            "vllm.v1.worker.gpu.buffer_utils", is_uva_available=lambda: True
        )
        gpu_pkg = _fake_module("vllm.v1.worker.gpu")
        gpu_pkg.buffer_utils = buffer_utils
        monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu", gpu_pkg)
        monkeypatch.setitem(
            sys.modules, "vllm.v1.worker.gpu.buffer_utils", buffer_utils
        )

        dummy_calls = []

        def _orig_dummy_run(self, *args, **kwargs):
            dummy_calls.append((args, kwargs))
            return "orig-result"

        runner_cls = type("GPUModelRunner", (), {"_dummy_run": _orig_dummy_run})
        model_runner_mod = _fake_module(
            "vllm.v1.worker.gpu.model_runner", GPUModelRunner=runner_cls
        )
        gpu_pkg.model_runner = model_runner_mod
        monkeypatch.setitem(
            sys.modules, "vllm.v1.worker.gpu.model_runner", model_runner_mod
        )

        warmups = []
        dispatch = _fake_module(
            "vllm_fl.dispatch", warmup_cached_ops=lambda **kw: warmups.append(kw)
        )
        monkeypatch.setitem(sys.modules, "vllm_fl.dispatch", dispatch)

        current_stream_before = torch.cuda.current_stream
        worker_module._install_v2_runner_compat()

        assert torch.cuda.Stream is stream_marker
        assert torch.cuda.Event is event_marker
        # musa lacks current_stream: the original binding survives.
        assert torch.cuda.current_stream is current_stream_before
        # Explicit-copy buffer path forced on.
        assert buffer_utils.is_uva_available() is False
        # Dispatch warmup installed around the V2 dummy run.
        wrapped = runner_cls._dummy_run
        assert getattr(wrapped, "_fl_dispatch_warmup", False) is True

        runner = runner_cls()
        assert runner._dummy_run(5, skip_eplb=True) == "orig-result"
        assert dummy_calls == [((5,), {"skip_eplb": True})]
        assert warmups == [{}]
        runner._dummy_run(6)
        assert warmups == [{}]  # warmed exactly once

    def test_marker_present_skips_rewrap(self, worker_module, monkeypatch):
        def _already_warm(self, *args, **kwargs):
            return None

        _already_warm._fl_dispatch_warmup = True
        runner_cls = type("GPUModelRunner", (), {"_dummy_run": _already_warm})
        model_runner_mod = _fake_module(
            "vllm.v1.worker.gpu.model_runner", GPUModelRunner=runner_cls
        )
        monkeypatch.setitem(
            sys.modules, "vllm.v1.worker.gpu.model_runner", model_runner_mod
        )
        worker_module._install_v2_dispatch_warmup()
        assert runner_cls._dummy_run is _already_warm


# ---------------------------------------------------------------------------
# WorkerFL.execute_model
# ---------------------------------------------------------------------------


class _FakeHandle:
    def __init__(self, name):
        self.name = name
        self.waited = 0

    def wait(self):
        self.waited += 1


class TestExecuteModel:
    """PP send/recv orchestration and the pooling-model pooling hooks."""

    def _worker(self, worker_module, *, runner, use_v2=False, pp_send=None):
        worker = _ns(
            _pp_send_work=pp_send if pp_send is not None else [],
            use_v2_model_runner=use_v2,
            model_runner=runner,
            vllm_config=_ns(parallel_config=_ns(distributed_executor_backend="mp")),
            profiler=None,
            profiler_config=None,
        )
        return _bind(worker, worker_module, "annotate_profile")

    def _pp_group(self, *, is_first=True, is_last=False, isend=None, irecv=None):
        group = _ns(
            is_first_rank=is_first,
            is_last_rank=is_last,
            isend_tensor_dict=isend or (lambda *a, **k: []),
        )
        if irecv is not None:
            group.irecv_tensor_dict = irecv
        return group

    def test_pending_send_work_waited_and_cleared(self, worker_module, monkeypatch):
        handle = _FakeHandle("prev")
        executed = {}

        class _Runner:
            is_pooling_model = False

            def execute_model(self, scheduler_output, intermediate):
                executed["intermediate"] = intermediate
                return None

        worker = self._worker(worker_module, runner=_Runner(), pp_send=[handle])
        monkeypatch.setattr(
            worker_module,
            "get_pp_group",
            lambda: self._pp_group(is_first=True, is_last=True),
        )
        monkeypatch.setattr(worker_module, "get_tp_group", lambda: _ns())
        result = worker_module.WorkerFL.execute_model(
            worker, _ns(total_num_scheduled_tokens=0)
        )
        assert result is None
        assert handle.waited == 1
        assert worker._pp_send_work == []
        assert executed["intermediate"] is None

    def test_non_first_rank_receives_async_intermediates(
        self, worker_module, monkeypatch
    ):
        comm_handle = _FakeHandle("comm")
        tensor_dict = {"hidden": object()}
        received = {}

        def _irecv(all_gather_group=None, all_gather_tensors=None):
            received["gather_tensors"] = all_gather_tensors
            return (tensor_dict, [comm_handle], [lambda: None])

        executed = {}

        class _Runner:
            is_pooling_model = False

            def execute_model(self, scheduler_output, intermediate):
                executed["intermediate"] = intermediate
                return None

        worker = self._worker(worker_module, runner=_Runner())
        monkeypatch.setattr(
            worker_module,
            "get_pp_group",
            lambda: self._pp_group(is_first=False, irecv=_irecv),
        )
        monkeypatch.setattr(worker_module, "get_tp_group", lambda: _ns())
        result = worker_module.WorkerFL.execute_model(
            worker, _ns(total_num_scheduled_tokens=4)
        )
        assert result is None
        intermediate = executed["intermediate"]
        assert isinstance(intermediate, worker_module.AsyncIntermediateTensors)
        assert intermediate.tensors is tensor_dict
        assert comm_handle.waited == 1  # .tensors access waited for comm

    def test_intermediate_output_is_sent_non_blocking(self, worker_module, monkeypatch):
        comm_handle = _FakeHandle("comm")
        output = worker_module.AsyncIntermediateTensors(
            {"hidden": object()}, comm_handles=[comm_handle]
        )
        send_handle = _FakeHandle("send")
        sent = {}

        def _isend(tensors, all_gather_group=None, all_gather_tensors=None):
            sent["tensors"] = tensors
            sent["gather"] = all_gather_tensors
            return [send_handle]

        class _Runner:
            is_pooling_model = False

            def execute_model(self, scheduler_output, intermediate):
                return output

        worker = self._worker(worker_module, runner=_Runner())
        monkeypatch.setattr(
            worker_module,
            "get_pp_group",
            lambda: self._pp_group(is_first=True, is_last=False, isend=_isend),
        )
        monkeypatch.setattr(worker_module, "get_tp_group", lambda: _ns())
        result = worker_module.WorkerFL.execute_model(
            worker, _ns(total_num_scheduled_tokens=2)
        )
        assert result is None
        assert worker._pp_send_work == [send_handle]
        assert sent["tensors"] == {"hidden": output.tensors["hidden"]}
        assert comm_handle.waited == 1

    def test_v2_pooling_output_none_pools_once(self, worker_module, monkeypatch):
        pooled = []

        class _Runner:
            is_pooling_model = True

            def execute_model(self, scheduler_output, intermediate):
                return None

            def pool(self):
                pooled.append(1)
                return None

        worker = self._worker(worker_module, runner=_Runner(), use_v2=True)
        monkeypatch.setattr(
            worker_module,
            "get_pp_group",
            lambda: self._pp_group(is_first=True, is_last=True),
        )
        monkeypatch.setattr(worker_module, "get_tp_group", lambda: _ns())
        result = worker_module.WorkerFL.execute_model(
            worker, _ns(total_num_scheduled_tokens=1)
        )
        assert result is None
        assert pooled == [1]

    def test_v2_pooling_after_send(self, worker_module, monkeypatch):
        output = worker_module.AsyncIntermediateTensors({"hidden": object()})
        pooled = []

        def _isend(tensors, all_gather_group=None, all_gather_tensors=None):
            return [_FakeHandle("send")]

        class _Runner:
            is_pooling_model = True

            def execute_model(self, scheduler_output, intermediate):
                return output

            def pool(self):
                pooled.append(1)

        worker = self._worker(worker_module, runner=_Runner(), use_v2=True)
        monkeypatch.setattr(
            worker_module,
            "get_pp_group",
            lambda: self._pp_group(is_first=True, is_last=False, isend=_isend),
        )
        monkeypatch.setattr(worker_module, "get_tp_group", lambda: _ns())
        result = worker_module.WorkerFL.execute_model(
            worker, _ns(total_num_scheduled_tokens=3)
        )
        assert result is None
        assert pooled == [1]
        assert len(worker._pp_send_work) == 1


# ---------------------------------------------------------------------------
# WorkerFL.annotate_profile
# ---------------------------------------------------------------------------


class TestAnnotateProfile:
    def _worker(self, worker_module, profiler, detailed=False):
        return _bind(
            _ns(
                profiler=profiler,
                vllm_config=_ns(
                    profiler_config=_ns(detailed_trace_annotation=detailed)
                ),
            ),
            worker_module,
            "annotate_profile",
        )

    def _iteration(self, **overrides):
        base = dict(
            num_ctx_requests=1,
            num_ctx_tokens=4,
            num_generation_requests=1,
            num_generation_tokens=6,
        )
        base.update(overrides)
        return _ns(**base)

    def test_no_profiler_yields_nullcontext(self, worker_module):
        worker = self._worker(worker_module, profiler=None)
        manager = worker.annotate_profile(_ns())
        assert isinstance(manager, type(contextlib.nullcontext()))
        with manager:
            pass

    def test_stopped_profiler_yields_nullcontext(self, worker_module):
        steps = []

        class _Profiler:
            is_running = False

            def step(self):
                steps.append(1)

        worker = self._worker(worker_module, profiler=_Profiler())
        with worker.annotate_profile(_ns()):
            pass
        assert steps == [1]

    def test_running_profiler_simple_annotation(self, worker_module, monkeypatch):
        monkeypatch.setattr(
            worker_module,
            "compute_iteration_details",
            lambda so: self._iteration(
                num_ctx_requests=2,
                num_ctx_tokens=8,
                num_generation_requests=1,
                num_generation_tokens=3,
            ),
        )
        annotations = []

        class _Profiler:
            is_running = True

            def step(self):
                pass

            def annotate_context_manager(self, annotation):
                annotations.append(annotation)
                return contextlib.nullcontext()

        worker = self._worker(worker_module, profiler=_Profiler())
        scheduler_output = _ns(num_scheduled_tokens={})
        with worker.annotate_profile(scheduler_output):
            pass
        assert annotations == ["execute_context_2(8)_generation_1(3)"]

    def test_detailed_annotation_splits_phases(self, worker_module, monkeypatch):
        monkeypatch.setattr(
            worker_module,
            "compute_iteration_details",
            lambda so: self._iteration(),
        )
        annotations = []

        class _Profiler:
            is_running = True

            def step(self):
                pass

            def annotate_context_manager(self, annotation):
                annotations.append(annotation)
                return contextlib.nullcontext()

        worker = self._worker(worker_module, profiler=_Profiler(), detailed=True)
        scheduler_output = _ns(
            scheduled_new_reqs=[_ns(req_id="a", num_computed_tokens=0)],
            scheduled_cached_reqs=_ns(
                req_ids=["b"],
                num_computed_tokens=[2],
                is_context_phase=lambda req_id: False,
            ),
            num_scheduled_tokens={"a": 4, "b": 6},
        )
        with worker.annotate_profile(scheduler_output):
            pass
        # ctx: req a (new) seq_len 4; gen: req b (cached, decode phase)
        # seq_len 2 + 6 = 8.
        assert annotations == [
            "execute_10_context_1(sq4sk4sqsq16sqsk16)_generation_1(sq6sk8sqsq36sqsk48)"
        ]

    def test_detailed_annotation_cached_context_request(
        self, worker_module, monkeypatch
    ):
        monkeypatch.setattr(
            worker_module,
            "compute_iteration_details",
            lambda so: self._iteration(
                num_ctx_requests=2,
                num_ctx_tokens=10,
                num_generation_requests=0,
                num_generation_tokens=0,
            ),
        )
        annotations = []

        class _Profiler:
            is_running = True

            def step(self):
                pass

            def annotate_context_manager(self, annotation):
                annotations.append(annotation)
                return contextlib.nullcontext()

        worker = self._worker(worker_module, profiler=_Profiler(), detailed=True)
        scheduler_output = _ns(
            scheduled_new_reqs=[_ns(req_id="a", num_computed_tokens=0)],
            scheduled_cached_reqs=_ns(
                req_ids=["b"],
                num_computed_tokens=[2],
                is_context_phase=lambda req_id: True,
            ),
            num_scheduled_tokens={"a": 4, "b": 6},
        )
        with worker.annotate_profile(scheduler_output):
            pass
        assert annotations == [
            "execute_10_context_2(sq10sk12sqsq52sqsk64)_generation_0(sq0sk0sqsq0sqsk0)"
        ]


# ---------------------------------------------------------------------------
# WorkerFL.profile lifecycle
# ---------------------------------------------------------------------------


class TestProfileLifecycle:
    def _worker(self, profiler_type, profiler=None):
        return _ns(
            profiler_config=_ns(profiler=profiler_type),
            profiler=profiler,
            rank=4,
            local_rank=1,
            vllm_config=_ns(),
        )

    def _stub_rank_suffix(self, monkeypatch):
        suffix_mod = _fake_module(
            "vllm.distributed.utils",
            get_worker_rank_suffix=lambda global_rank: f"rank{global_rank}",
        )
        monkeypatch.setitem(sys.modules, "vllm.distributed.utils", suffix_mod)

    def test_cuda_profiler_started(self, worker_module, monkeypatch):
        self._stub_rank_suffix(monkeypatch)
        created = {}

        class _Wrapper:
            def __init__(self, config):
                created["config"] = config
                self.starts = 0

            def start(self):
                self.starts += 1

        monkeypatch.setattr(worker_module, "CudaProfilerWrapper", _Wrapper)
        worker = self._worker("cuda")
        worker_module.WorkerFL.profile(worker, is_start=True)
        assert isinstance(worker.profiler, _Wrapper)
        assert worker.profiler.starts == 1
        assert created["config"] is worker.profiler_config

    def test_torch_profiler_receives_trace_name(self, worker_module, monkeypatch):
        self._stub_rank_suffix(monkeypatch)
        created = {}

        class _Wrapper:
            def __init__(self, config, **kwargs):
                created.update(kwargs)

            def start(self):
                pass

        monkeypatch.setattr(worker_module, "TorchProfilerWrapper", _Wrapper)
        worker = self._worker("torch")
        worker_module.WorkerFL.profile(worker, is_start=True, profile_prefix="runC")
        assert created["worker_name"] == "runC_rank4"
        assert created["local_rank"] == 1
        assert created["activities"] == ["CPU", "CUDA"]

    def test_proton_profiler_reset_after_stop(self, worker_module, monkeypatch):
        self._stub_rank_suffix(monkeypatch)
        events = []

        class _Wrapper:
            def __init__(self, config, worker_name=None):
                events.append(("create", worker_name))

            def start(self):
                events.append(("start",))

            def stop(self):
                events.append(("stop",))

        monkeypatch.setattr(worker_module, "ProtonProfilerWrapper", _Wrapper)
        worker = self._worker("proton")
        worker_module.WorkerFL.profile(worker, is_start=True, profile_prefix="pfx")
        assert events[0] == ("create", "pfx_rank4")
        worker_module.WorkerFL.profile(worker, is_start=False)
        assert events == [
            ("create", "pfx_rank4"),
            ("start",),
            ("stop",),
        ]
        # Proton wrappers are recreated so a later prefix is honoured.
        assert worker.profiler is None

    def test_non_proton_profiler_survives_stop(self, worker_module, monkeypatch):
        self._stub_rank_suffix(monkeypatch)

        class _Wrapper:
            def __init__(self, config, **kwargs):
                pass

            def start(self):
                pass

            def stop(self):
                pass

        monkeypatch.setattr(worker_module, "TorchProfilerWrapper", _Wrapper)
        worker = self._worker("torch")
        worker_module.WorkerFL.profile(worker, is_start=True)
        profiler = worker.profiler
        worker_module.WorkerFL.profile(worker, is_start=False)
        assert worker.profiler is profiler

    def test_invalid_profiler_raises(self, worker_module, monkeypatch):
        self._stub_rank_suffix(monkeypatch)
        worker = self._worker("bogus")
        with pytest.raises(ValueError, match="Invalid profiler"):
            worker_module.WorkerFL.profile(worker, is_start=True)

    def test_stop_without_profiler_warns(self, worker_module, monkeypatch, caplog):
        self._stub_rank_suffix(monkeypatch)
        worker = self._worker("torch", profiler=None)
        with caplog.at_level("WARNING"):
            worker_module.WorkerFL.profile(worker, is_start=False)
        assert any("Profiler was not started" in r.message for r in caplog.records)

    def test_existing_wrapper_reused_on_restart(self, worker_module, monkeypatch):
        self._stub_rank_suffix(monkeypatch)
        constructions = []

        class _Wrapper:
            def __init__(self, config, **kwargs):
                constructions.append(1)

        monkeypatch.setattr(worker_module, "TorchProfilerWrapper", _Wrapper)

        class _Existing:
            starts = 0

            def start(self):
                self.starts += 1

        existing = _Existing()
        worker = self._worker("torch", profiler=existing)
        worker_module.WorkerFL.profile(worker, is_start=True)
        assert existing.starts == 1
        assert constructions == []


# ---------------------------------------------------------------------------
# WorkerFL.shutdown
# ---------------------------------------------------------------------------


class TestShutdown:
    def test_full_path_releases_every_resource(self, worker_module, monkeypatch):
        calls = []
        monkeypatch.setattr(
            worker_module,
            "ensure_kv_transfer_shutdown",
            lambda: calls.append("kv"),
        )
        monkeypatch.setattr(
            worker_module,
            "ensure_ec_transfer_shutdown",
            lambda: calls.append("ec"),
        )
        released = []
        cumem = _fake_module("vllm.device_allocator.cumem")

        class _CuMemAllocator:
            instance = _ns(release_pools=lambda: released.append(1))

        cumem.CuMemAllocator = _CuMemAllocator
        monkeypatch.setitem(sys.modules, "vllm.device_allocator.cumem", cumem)
        _stub_platform(monkeypatch, worker_module, is_cuda_alike=lambda: True)
        worker = _ns(
            profiler=_ns(shutdown=lambda: calls.append("profiler")),
            weight_transfer_engine=_ns(shutdown=lambda: calls.append("engine")),
            model_runner=_ns(shutdown=lambda: calls.append("runner")),
        )
        worker_module.WorkerFL.shutdown(worker)
        assert calls == ["kv", "ec", "profiler", "engine", "runner"]
        assert released == [1]

    def test_missing_optional_members_do_not_raise(self, worker_module, monkeypatch):
        calls = []
        monkeypatch.setattr(
            worker_module,
            "ensure_kv_transfer_shutdown",
            lambda: calls.append("kv"),
        )
        monkeypatch.setattr(
            worker_module,
            "ensure_ec_transfer_shutdown",
            lambda: calls.append("ec"),
        )
        _stub_platform(monkeypatch, worker_module, is_cuda_alike=lambda: False)
        worker = _ns(profiler=None)
        worker_module.WorkerFL.shutdown(worker)
        assert calls == ["kv", "ec"]


# ---------------------------------------------------------------------------
# init_worker_distributed_environment
# ---------------------------------------------------------------------------


class TestInitDistributedEnvironment:
    def _stubs(self, worker_module, monkeypatch):
        calls = {}

        invariance_mod = _fake_module(
            "vllm.model_executor.determinism.batch_invariant",
            init_batch_invariance=lambda: calls.setdefault("invariance", []).append(1),
        )
        monkeypatch.setitem(
            sys.modules,
            "vllm.model_executor.determinism.batch_invariant",
            invariance_mod,
        )
        for name, fn in (
            (
                "override_envs_for_eplb",
                lambda pc, moe_backend: calls.setdefault("eplb", []).append(
                    (pc, moe_backend)
                ),
            ),
            (
                "set_custom_all_reduce",
                lambda value: calls.setdefault("custom_ar", []).append(value),
            ),
            (
                "init_distributed_environment",
                lambda *a, **k: calls.setdefault("init", []).append((a, k)),
            ),
            (
                "ensure_model_parallel_initialized",
                lambda *a: calls.setdefault("mp", []).append(a),
            ),
            (
                "ensure_ec_transfer_initialized",
                lambda cfg: calls.setdefault("ec", []).append(cfg),
            ),
        ):
            monkeypatch.setattr(worker_module, name, fn)
        return calls

    def test_backend_normalized_timeout_and_env_fallback(
        self, worker_module, monkeypatch
    ):
        calls = self._stubs(worker_module, monkeypatch)
        _stub_platform(
            monkeypatch, worker_module, device_type="npu", vendor_name="ascend"
        )
        parallel_config = _ns(
            world_size=2,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            disable_custom_all_reduce=False,
            distributed_timeout_seconds=99,
        )
        vllm_config = _ns(
            parallel_config=parallel_config, kernel_config=_ns(moe_backend="auto")
        )
        worker_module.init_worker_distributed_environment(
            vllm_config,
            rank=3,
            distributed_init_method=None,
            local_rank=1,
            backend="flagcx",
        )
        assert calls["init"] == [
            ((2, 3, "env://", 1, "hccl", timedelta(seconds=99)), {})
        ]
        assert calls["mp"] == [(1, 1, 1, 1)]
        assert calls["custom_ar"] == [True]
        assert calls["ec"] == [vllm_config]
        assert calls["eplb"][0] == (parallel_config, "auto")

    def test_explicit_init_method_and_no_timeout(self, worker_module, monkeypatch):
        calls = self._stubs(worker_module, monkeypatch)
        _stub_platform(monkeypatch, worker_module)
        vllm_config = _ns(
            parallel_config=_ns(
                world_size=1,
                tensor_parallel_size=2,
                pipeline_parallel_size=2,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                disable_custom_all_reduce=True,
                distributed_timeout_seconds=None,
            ),
            kernel_config=_ns(moe_backend=None),
        )
        worker_module.init_worker_distributed_environment(
            vllm_config,
            rank=0,
            distributed_init_method="tcp://x",
            local_rank=0,
            backend="nccl",
        )
        assert calls["init"] == [((1, 0, "tcp://x", 0, "nccl", None), {})]
        assert calls["mp"] == [(2, 2, 1, 1)]
        assert calls["custom_ar"] == [False]


# ---------------------------------------------------------------------------
# _scoped_allocator_max_split
# ---------------------------------------------------------------------------


class TestScopedAllocatorMaxSplit:
    def test_non_cuda_platform_is_passthrough(self, worker_module, monkeypatch):
        settings = []
        monkeypatch.setattr(
            torch._C,
            "_accelerator_setAllocatorSettings",
            settings.append,
            raising=False,
        )
        _stub_platform(monkeypatch, worker_module, is_cuda=lambda: False)
        worker = _ns()
        with worker_module.WorkerFL._scoped_allocator_max_split(worker, 20):
            settings.append("body")
        assert settings == ["body"]

    def test_cuda_restores_configured_split_size(self, worker_module, monkeypatch):
        settings = []
        monkeypatch.setattr(
            torch._C,
            "_accelerator_setAllocatorSettings",
            settings.append,
            raising=False,
        )
        monkeypatch.setenv(
            "PYTORCH_CUDA_ALLOC_CONF", "backend:native,max_split_size_mb:128"
        )
        _stub_platform(monkeypatch, worker_module, is_cuda=lambda: True)
        worker = _ns()
        with worker_module.WorkerFL._scoped_allocator_max_split(worker, 20):
            pass
        assert settings == ["max_split_size_mb:20", "max_split_size_mb:128"]

    def test_cuda_without_env_restores_size_max(self, worker_module, monkeypatch):
        settings = []
        monkeypatch.setattr(
            torch._C,
            "_accelerator_setAllocatorSettings",
            settings.append,
            raising=False,
        )
        monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
        _stub_platform(monkeypatch, worker_module, is_cuda=lambda: True)
        worker = _ns()
        with worker_module.WorkerFL._scoped_allocator_max_split(worker, 20):
            pass
        size_max_mb = (2**64 - 1) // (1024 * 1024)
        assert settings == [
            "max_split_size_mb:20",
            f"max_split_size_mb:{size_max_mb}",
        ]


# ---------------------------------------------------------------------------
# WorkerFL.load_model
# ---------------------------------------------------------------------------


class TestLoadModel:
    def _worker(
        self,
        worker_module,
        *,
        use_v2=False,
        device_type="cuda",
        weight_transfer_config=None,
    ):
        loaded = []

        class _Runner:
            def load_model(self, *, load_dummy_weights=False):
                loaded.append(load_dummy_weights)
                return None

            def get_model(self):
                return "model"

        worker = _ns(
            model_runner=_Runner(),
            vllm_config=_ns(
                parallel_config=_ns(distributed_executor_backend="mp"),
                compilation_config=_ns(mode=worker_module.CompilationMode.VLLM_COMPILE),
                weight_transfer_config=weight_transfer_config,
                model_config=_ns(enable_cumem_allocator=False, enable_sleep_mode=False),
            ),
            device=_ns(type=device_type),
            use_v2_model_runner=use_v2,
        )
        _bind(
            worker,
            worker_module,
            "_maybe_get_memory_pool_context",
            "_scoped_allocator_max_split",
        )
        return worker, loaded

    def _context_stubs(self, worker_module, monkeypatch, platform):
        entered = []

        @contextlib.contextmanager
        def _config_ctx(cfg):
            entered.append(cfg)
            yield

        monkeypatch.setattr(worker_module, "set_current_vllm_config", _config_ctx)
        return entered

    def test_default_load_runs_under_contexts(self, worker_module, monkeypatch):
        platform = _stub_platform(monkeypatch, worker_module)
        entered = self._context_stubs(worker_module, monkeypatch, platform)
        worker, loaded = self._worker(worker_module)
        worker_module.WorkerFL.load_model(worker)
        assert loaded == [False]
        assert entered == [worker.vllm_config]

    def test_dummy_weights_flag_forwarded(self, worker_module, monkeypatch):
        platform = _stub_platform(monkeypatch, worker_module)
        self._context_stubs(worker_module, monkeypatch, platform)
        worker, loaded = self._worker(worker_module)
        worker_module.WorkerFL.load_model(worker, load_dummy_weights=True)
        assert loaded == [True]

    def test_metax_v2_warms_cached_ops(self, worker_module, monkeypatch):
        platform = _stub_platform(monkeypatch, worker_module, vendor_name="metax")
        self._context_stubs(worker_module, monkeypatch, platform)
        threads = []
        monkeypatch.setattr(
            worker_module,
            "set_torch_threads_for_runtime",
            lambda: threads.append(1),
        )
        warmups = []
        dispatch = _fake_module(
            "vllm_fl.dispatch",
            warmup_cached_ops=lambda **kw: warmups.append(kw),
        )
        monkeypatch.setitem(sys.modules, "vllm_fl.dispatch", dispatch)
        worker, _ = self._worker(worker_module, use_v2=True)
        worker_module.WorkerFL.load_model(worker)
        assert warmups == [{}]
        assert threads == [1]

    def test_v1_runner_skips_metax_warmup(self, worker_module, monkeypatch):
        platform = _stub_platform(monkeypatch, worker_module, vendor_name="metax")
        self._context_stubs(worker_module, monkeypatch, platform)
        warmups = []
        dispatch = _fake_module(
            "vllm_fl.dispatch",
            warmup_cached_ops=lambda **kw: warmups.append(kw),
        )
        monkeypatch.setitem(sys.modules, "vllm_fl.dispatch", dispatch)
        worker, _ = self._worker(worker_module, use_v2=False)
        worker_module.WorkerFL.load_model(worker)
        assert warmups == []

    def test_weight_transfer_engine_created(self, worker_module, monkeypatch):
        platform = _stub_platform(monkeypatch, worker_module)
        self._context_stubs(worker_module, monkeypatch, platform)
        created = []

        def _create_engine(config, cfg, device, model):
            created.append((config, device, model))
            return "engine"

        factory = _ns(create_engine=_create_engine)
        monkeypatch.setattr(worker_module, "WeightTransferEngineFactory", factory)
        worker, _ = self._worker(
            worker_module, weight_transfer_config=_ns(backend="nccl")
        )
        worker_module.WorkerFL.load_model(worker)
        assert worker.weight_transfer_engine == "engine"
        assert created == [
            (worker.vllm_config.weight_transfer_config, worker.device, "model")
        ]

    def test_npu_device_sets_torch_threads(self, worker_module, monkeypatch):
        platform = _stub_platform(monkeypatch, worker_module)
        self._context_stubs(worker_module, monkeypatch, platform)
        threads = []
        monkeypatch.setattr(
            worker_module,
            "set_torch_threads_for_runtime",
            lambda: threads.append(1),
        )
        worker, _ = self._worker(worker_module, device_type="npu")
        worker_module.WorkerFL.load_model(worker)
        assert threads == [1]


# ---------------------------------------------------------------------------
# WorkerFL.determine_available_memory
# ---------------------------------------------------------------------------


class TestDetermineAvailableMemory:
    def _worker(self, worker_module, *, kv_cache_memory_bytes=None):
        profile_runs = []

        class _Runner:
            def profile_run(self):
                profile_runs.append(1)

        worker = _ns(
            cache_config=_ns(
                kv_cache_memory_bytes=kv_cache_memory_bytes,
                gpu_memory_utilization=0.9,
            ),
            model_runner=_Runner(),
            init_snapshot=_ns(free_memory=8, total_memory=16),
            model_config=_ns(multimodal_config=_ns()),
            parallel_config=_ns(_api_process_count=2),
            vllm_config=_ns(parallel_config=_ns(distributed_executor_backend="mp")),
        )
        return worker, profile_runs

    def _disable_startup_plan(self, worker_module, monkeypatch):
        monkeypatch.setattr(
            worker_module, "maybe_apply_startup_plan", lambda worker: None
        )

    def test_txda_env_override_budget(self, worker_module, monkeypatch):
        _stub_platform(monkeypatch, worker_module, device_type="txda")
        monkeypatch.setenv("VLLM_TXDA_KV_CACHE_SIZE", "12345")
        worker, _ = self._worker(worker_module)
        result = worker_module.WorkerFL.determine_available_memory(worker)
        assert result == 12345

    def test_txda_default_budget_when_env_unset(self, worker_module, monkeypatch):
        _stub_platform(monkeypatch, worker_module, device_type="txda")
        monkeypatch.delenv("VLLM_TXDA_KV_CACHE_SIZE", raising=False)
        worker, _ = self._worker(worker_module)
        result = worker_module.WorkerFL.determine_available_memory(worker)
        assert result == 20 * worker_module.GiB_bytes

    def test_txda_invalid_env_value_raises(self, worker_module, monkeypatch):
        _stub_platform(monkeypatch, worker_module, device_type="txda")
        monkeypatch.setenv("VLLM_TXDA_KV_CACHE_SIZE", "not-a-number")
        worker, _ = self._worker(worker_module)
        with pytest.raises(ValueError, match="positive integer"):
            worker_module.WorkerFL.determine_available_memory(worker)

    def test_txda_non_positive_budget_raises(self, worker_module, monkeypatch):
        _stub_platform(monkeypatch, worker_module, device_type="txda")
        worker, _ = self._worker(worker_module, kv_cache_memory_bytes=-5)
        with pytest.raises(ValueError, match="must be positive"):
            worker_module.WorkerFL.determine_available_memory(worker)

    def test_explicit_budget_skips_memory_profiling(self, worker_module, monkeypatch):
        _stub_platform(monkeypatch, worker_module)
        self._disable_startup_plan(worker_module, monkeypatch)
        reserved = []

        def _reserve(budget, mm_config, api_count):
            reserved.append((budget, mm_config, api_count))
            return "reserved"

        monkeypatch.setattr(
            worker_module,
            "reserve_mm_ipc_gpu_memory",
            _reserve,
        )
        worker, profile_runs = self._worker(worker_module, kv_cache_memory_bytes=4096)
        result = worker_module.WorkerFL.determine_available_memory(worker)
        assert result == "reserved"
        assert profile_runs == [1]
        assert reserved == [(4096, worker.model_config.multimodal_config, 2)]


# ---------------------------------------------------------------------------
# Remaining RPC delegations
# ---------------------------------------------------------------------------


class TestSmallWorkerSurfaces:
    def test_handle_ft_command_delegates_to_sentinel(self, worker_module):
        worker = _ns(worker_sentinel=_ns(handle_command=lambda req: ("ok", req)))
        assert worker_module.WorkerFL.handle_ft_command(worker, "req") == (
            "ok",
            "req",
        )

    def test_save_sharded_state_uses_state_loader(self, worker_module, monkeypatch):
        saved = []

        class _ShardedStateLoader:
            @staticmethod
            def save_model(model, path, pattern=None, max_size=None):
                saved.append((model, path, pattern, max_size))

        loader_mod = _fake_module(
            "vllm.model_executor.model_loader",
            ShardedStateLoader=_ShardedStateLoader,
        )
        monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader", loader_mod)
        worker = _ns(model_runner=_ns(model="model"))
        worker_module.WorkerFL.save_sharded_state(
            worker, "/tmp/x", pattern="p*", max_size=5
        )
        assert saved == [("model", "/tmp/x", "p*", 5)]

    def test_save_tensorized_model_uses_tensorizer(self, worker_module, monkeypatch):
        saved = []
        monkeypatch.setattr(
            worker_module,
            "TensorizerLoader",
            _ns(
                save_model=lambda model, tensorizer_config, model_config: saved.append(
                    (model, tensorizer_config, model_config)
                )
            ),
        )
        worker = _bind(
            _ns(
                model_runner=_ns(get_model=lambda: "model"),
                model_config=_ns(dtype="fp16"),
            ),
            worker_module,
            "get_model",
        )
        worker_module.WorkerFL.save_tensorized_model(worker, "tensor-cfg")
        assert saved == [("model", "tensor-cfg", worker.model_config)]

    def test_get_compilation_match_table(self, worker_module, monkeypatch):
        match_mod = _fake_module(
            "vllm.compilation.passes.vllm_inductor_pass",
            get_match_table=lambda: "table",
        )
        monkeypatch.setitem(
            sys.modules,
            "vllm.compilation.passes.vllm_inductor_pass",
            match_mod,
        )
        assert worker_module.WorkerFL.get_compilation_match_table(_ns()) == "table"

    def test_reload_weights_enters_config_context(self, worker_module, monkeypatch):
        entered = []

        @contextlib.contextmanager
        def _config_ctx(cfg):
            entered.append(cfg)
            yield

        monkeypatch.setattr(worker_module, "set_current_vllm_config", _config_ctx)
        reloaded = []
        worker = _ns(
            vllm_config=_ns(),
            model_runner=_ns(reload_weights=lambda *a, **k: reloaded.append((a, k))),
        )
        worker_module.WorkerFL.reload_weights(worker, 1, two=2)
        assert entered == [worker.vllm_config]
        assert reloaded == [((1,), {"two": 2})]

    def test_update_config_delegates(self, worker_module):
        updated = []
        worker = _ns(
            model_runner=_ns(update_config=lambda overrides: updated.append(overrides))
        )
        worker_module.WorkerFL.update_config(worker, {"a": 1})
        assert updated == [{"a": 1}]
