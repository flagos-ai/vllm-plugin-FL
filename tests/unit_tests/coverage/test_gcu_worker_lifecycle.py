# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the GCU worker lifecycle helpers.

``vllm_fl/dispatch/backends/vendor/gcu/worker/worker.py`` subclasses vLLM's
GPU worker. The parts that do not touch a device are pure Python: the
constructor's environment/scheduler wiring, the sleep-mode memory-pool
context, the no-op allocator split context, the three inference-mode
passthroughs, and the warmup-size arithmetic in ``compile_or_warm_up_model``.

The source is imported against a baseline of fake ``vllm`` modules so no vLLM
or GCU runtime is required. The autouse fixture restores the module and
attribute state after each test, and log assertions use a temporary handler
attached directly to the source logger.
"""

import importlib.util
import logging
import os
import sys
from contextlib import contextmanager, nullcontext
from io import StringIO
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_SOURCE = _REPOSITORY_ROOT / "vllm_fl/dispatch/backends/vendor/gcu/worker/worker.py"

_MANAGED_CALLS = []
_BASE_CALLS = []
_RUNTIME_CALLS = []
_KERNEL_WARMUP_CALLS = []
_SEED_CALLS = []
_GC_CALLS = []


def _install_chain(monkeypatch, dotted, **attributes):
    """Register every level of ``dotted`` and link the parents.

    Existing modules are reused so later chains do not reset the attributes
    installed by an earlier one. Every ``sys.modules`` entry and parent
    attribute written here is undone by ``monkeypatch`` teardown, so an
    already-imported real ``vllm`` in CI never keeps a stub attribute after
    the test.
    """
    parts = dotted.split(".")
    parent = None
    for depth in range(1, len(parts) + 1):
        name = ".".join(parts[:depth])
        module = sys.modules.get(name)
        if module is None:
            module = ModuleType(name)
            monkeypatch.setitem(sys.modules, name, module)
        if parent is not None:
            monkeypatch.setattr(parent, parts[depth - 1], module, raising=False)
        parent = module
    for name, value in attributes.items():
        monkeypatch.setattr(parent, name, value, raising=False)
    return parent


class _BaseWorker:
    def __init__(
        self,
        vllm_config,
        local_rank,
        rank,
        distributed_init_method,
        is_driver_worker=False,
    ):
        self.rank = rank
        _BASE_CALLS.append(
            (vllm_config, local_rank, rank, distributed_init_method, is_driver_worker)
        )

    def determine_available_memory(self):
        _BASE_CALLS.append("determine_available_memory")
        return "memory"

    def sample_tokens(self, grammar_output):
        _BASE_CALLS.append(("sample_tokens", grammar_output))
        return "sampled"

    def execute_model(self, scheduler_output):
        _BASE_CALLS.append(("execute_model", scheduler_output))
        return "executed"


class _CompilationTimes:
    def __init__(self, language_model=None, encoder=None):
        self.language_model = language_model
        self.encoder = encoder


class _MemorySnapshot:
    def __init__(self, device=None, free_memory=0, total_memory=0):
        self.device = device
        self.free_memory = free_memory
        self.total_memory = total_memory


class _CompilationMode:
    NONE = "none"
    VLLM_COMPILE = "vllm_compile"


class _CUDAGraphMode:
    NONE = "NONE"
    PIECEWISE = "PIECEWISE"


def _managed_inference_mode():
    def decorator(fn):
        def wrapper(*args, **kwargs):
            _MANAGED_CALLS.append(fn.__name__)
            return fn(*args, **kwargs)

        wrapper.__name__ = fn.__name__
        wrapper._managed = True
        return wrapper

    return decorator


def _instrument(**kwargs):
    def decorator(fn):
        fn._instrument_span = kwargs.get("span_name")
        return fn

    return decorator


def _kernel_warmup(worker):
    _KERNEL_WARMUP_CALLS.append(worker)


def _set_random_seed(seed, *args):
    _SEED_CALLS.append((seed, args))


def _freeze_gc_heap():
    _GC_CALLS.append("freeze")


def _maybe_attach_gc_debug_callback():
    _GC_CALLS.append("debug")


def _enable_gpu_sync_check():
    _GC_CALLS.append("sync")


def _initialize_fl_runtime(rank):
    _RUNTIME_CALLS.append(rank)


def _install_worker_stubs(monkeypatch):
    """Install the fake vLLM baseline the worker source imports against.

    The chains cover every module-level import of ``worker.py``; the whole
    baseline is restored by ``monkeypatch`` when the test tears down.
    """
    _install_chain(
        monkeypatch,
        "vllm.config",
        CUDAGraphMode=_CUDAGraphMode,
    )
    _install_chain(
        monkeypatch,
        "vllm.config.compilation",
        CompilationMode=_CompilationMode,
    )
    _install_chain(
        monkeypatch,
        "vllm.device_allocator",
        get_mem_allocator_instance=lambda: SimpleNamespace(
            get_current_usage=lambda: 0,
            use_memory_pool=lambda tag: nullcontext(),
        ),
    )
    _install_chain(
        monkeypatch,
        "vllm.distributed.parallel_state",
        get_pp_group=lambda: SimpleNamespace(is_last_rank=True),
    )
    _install_chain(
        monkeypatch,
        "vllm.logger",
        init_logger=lambda name: logging.getLogger(f"contract.{name}"),
    )
    _install_chain(
        monkeypatch,
        "vllm.model_executor.model_loader",
        get_model_loader=lambda load_config: SimpleNamespace(
            get_external_weight_memory=lambda config: 0
        ),
    )
    _install_chain(
        monkeypatch,
        "vllm.model_executor.warmup.kernel_warmup",
        kernel_warmup=_kernel_warmup,
    )
    _install_chain(
        monkeypatch,
        "vllm.platforms",
        current_platform=SimpleNamespace(device_type="gcu"),
    )
    _install_chain(
        monkeypatch,
        "vllm.tracing",
        instrument=_instrument,
    )
    _install_chain(
        monkeypatch,
        "vllm.utils.flashinfer",
        warn_if_flashinfer_kernels_missing=lambda: None,
    )
    _install_chain(
        monkeypatch,
        "vllm.utils.gc_utils",
        freeze_gc_heap=_freeze_gc_heap,
        maybe_attach_gc_debug_callback=_maybe_attach_gc_debug_callback,
    )
    _install_chain(
        monkeypatch,
        "vllm.utils.gpu_sync_debug",
        enable_gpu_sync_check=_enable_gpu_sync_check,
    )
    _install_chain(
        monkeypatch,
        "vllm.utils.mem_constants",
        GiB_bytes=1 << 30,
    )
    _install_chain(
        monkeypatch,
        "vllm.utils.mem_utils",
        MemorySnapshot=_MemorySnapshot,
        format_gib=lambda value: f"{value / (1 << 30):.2f}",
    )
    _install_chain(
        monkeypatch,
        "vllm.utils.torch_utils",
        set_random_seed=_set_random_seed,
    )
    _install_chain(
        monkeypatch,
        "vllm.v1.worker.gpu.cudagraph_utils",
        has_compiled_submodule=lambda model: True,
    )
    _install_chain(
        monkeypatch,
        "vllm.v1.worker.gpu.warmup",
        warmup_kernels=lambda *args: None,
    )
    _install_chain(
        monkeypatch,
        "vllm.v1.worker.gpu_worker",
        Worker=_BaseWorker,
        init_worker_distributed_environment=lambda *args: None,
    )
    _install_chain(
        monkeypatch,
        "vllm.v1.worker.startup_plan",
        maybe_save_startup_plan=lambda *args: None,
    )
    _install_chain(
        monkeypatch,
        "vllm.v1.worker.utils",
        request_memory=lambda *args: 0,
    )
    _install_chain(
        monkeypatch,
        "vllm.v1.worker.worker_base",
        CompilationTimes=_CompilationTimes,
    )
    _install_chain(
        monkeypatch,
        "vllm_fl.dispatch.io_common",
        managed_inference_mode=_managed_inference_mode,
    )
    _install_chain(
        monkeypatch,
        "vllm_fl.worker.runtime",
        _initialize_fl_runtime=_initialize_fl_runtime,
    )


_LOADED = False


def _load_under_test(monkeypatch):
    """Load the GCU worker source once, at test time (never at collection).

    Must run while the fake baseline from ``_install_worker_stubs`` is
    active so every ``vllm``/``vllm_fl`` import resolves to a stub.
    """
    global _LOADED, gcu_worker
    if _LOADED:
        return
    spec = importlib.util.spec_from_file_location("gcu_worker_under_test", _SOURCE)
    gcu_worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gcu_worker)
    _LOADED = True


@pytest.fixture(autouse=True)
def _under_test(monkeypatch):
    """Install the worker stubs and load the source; monkeypatch undoes both."""
    _install_worker_stubs(monkeypatch)
    _load_under_test(monkeypatch)
    yield


@pytest.fixture(autouse=True)
def _reset_recorders():
    for recorder in (
        _MANAGED_CALLS,
        _BASE_CALLS,
        _RUNTIME_CALLS,
        _KERNEL_WARMUP_CALLS,
        _SEED_CALLS,
        _GC_CALLS,
    ):
        recorder.clear()


@contextmanager
def _captured_logs(logger):
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    previous_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield stream
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)


class _Range:
    def __init__(self, start, end):
        self.start = start
        self.end = end

    def __contains__(self, value):
        return self.start <= value < self.end


class _FakeModelRunner:
    def __init__(self):
        self.dummy_calls = []
        self.sampler_calls = []
        self.pooler_calls = []
        self.removed_loras = []
        self.lora_config = "lora-config"
        self.is_pooling_model = False
        self.capture_calls = 0

    def get_model(self):
        return "model"

    def _dummy_run(self, *args, **kwargs):
        self.dummy_calls.append((args, kwargs))
        return "hidden", "last-hidden"

    def _dummy_sampler_run(self, **kwargs):
        self.sampler_calls.append(kwargs)

    def _dummy_pooler_run(self, hidden_states):
        self.pooler_calls.append(hidden_states)

    def maybe_remove_all_loras(self, lora_config):
        self.removed_loras.append(lora_config)

    def capture_model(self):
        self.capture_calls += 1
        return 0


def _make_worker(**overrides):
    worker = object.__new__(gcu_worker.WorkerGCU)
    compilation_config = SimpleNamespace(
        mode=_CompilationMode.NONE,
        backend="eager",
        compile_sizes=None,
        cudagraph_mode=_CUDAGraphMode.NONE,
        cudagraph_capture_sizes=None,
        get_compile_ranges=lambda: [],
        compilation_time=0.25,
        encoder_compilation_time=0.5,
    )
    defaults = {
        "vllm_config": SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True, seed=7),
            compilation_config=compilation_config,
            kernel_config=SimpleNamespace(enable_jit_warmup=False),
        ),
        "compilation_config": compilation_config,
        "model_config": SimpleNamespace(enforce_eager=True, seed=7),
        "cache_config": SimpleNamespace(kv_cache_memory_bytes=1),
        "parallel_config": SimpleNamespace(data_parallel_index=0),
        "scheduler_config": SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=32),
        "model_runner": _FakeModelRunner(),
        "use_v2_model_runner": False,
        "randomize_dummy_inputs": False,
        "jit_monitor_calls": [],
    }
    defaults.update(overrides)
    for name, value in defaults.items():
        setattr(worker, name, value)
    worker.jit_monitor_calls = defaults["jit_monitor_calls"]
    worker._maybe_activate_jit_monitor = lambda: worker.jit_monitor_calls.append(
        "activated"
    )
    return worker


@pytest.mark.parametrize(
    ("num_speculative_tokens", "async_scheduling", "expected"),
    [
        (1, True, "vllm_fl.worker.scheduler_fl.AsyncSchedulerFL"),
        (1, False, "original"),
        (2, True, "original"),
    ],
)
def test_init_wires_cache_dir_scheduler_and_runtime(
    monkeypatch, num_speculative_tokens, async_scheduling, expected
):
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    scheduler_config = SimpleNamespace(
        async_scheduling=async_scheduling, scheduler_cls="original"
    )
    vllm_config = SimpleNamespace(
        num_speculative_tokens=num_speculative_tokens,
        scheduler_config=scheduler_config,
    )

    worker = object.__new__(gcu_worker.WorkerGCU)
    gcu_worker.WorkerGCU.__init__(
        worker, vllm_config, local_rank=0, rank=3, distributed_init_method="tcp://"
    )

    assert os.environ["TRITON_CACHE_DIR"] == "/tmp/triton-cache-fl-rank-3"
    assert scheduler_config.scheduler_cls == expected
    assert worker.rank == 3
    assert [(vllm_config, 0, 3, "tcp://", False)] == _BASE_CALLS
    assert _RUNTIME_CALLS == [3]


def test_init_keeps_existing_triton_cache_dir(monkeypatch):
    monkeypatch.setenv("TRITON_CACHE_DIR", "/custom/cache")
    vllm_config = SimpleNamespace(
        num_speculative_tokens=0,
        scheduler_config=SimpleNamespace(async_scheduling=False, scheduler_cls="x"),
    )

    worker = object.__new__(gcu_worker.WorkerGCU)
    gcu_worker.WorkerGCU.__init__(worker, vllm_config, 0, 1, "tcp://")

    assert os.environ["TRITON_CACHE_DIR"] == "/custom/cache"


def test_memory_pool_context_returns_nullcontext_without_sleep(monkeypatch):
    allocator = SimpleNamespace(
        calls=[],
        get_current_usage=lambda: 0,
        use_memory_pool=lambda tag: allocator.calls.append(tag) or nullcontext(),
    )
    monkeypatch.setattr(gcu_worker, "get_mem_allocator_instance", lambda: allocator)
    platform = SimpleNamespace(is_sleep_mode_available=lambda: False)
    monkeypatch.setattr(gcu_worker, "current_platform", platform)
    worker = _make_worker(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(enable_sleep_mode=False)
        )
    )

    context = gcu_worker.WorkerGCU._maybe_get_memory_pool_context(worker, "weights")

    assert isinstance(context, nullcontext)
    assert allocator.calls == []


def test_memory_pool_context_uses_allocator_and_asserts_weights(monkeypatch):
    usage = {"value": 5}
    calls = []

    def _use_memory_pool(tag):
        calls.append(tag)
        return "pool-context"

    allocator = SimpleNamespace(
        get_current_usage=lambda: usage["value"],
        use_memory_pool=_use_memory_pool,
    )
    monkeypatch.setattr(gcu_worker, "get_mem_allocator_instance", lambda: allocator)
    monkeypatch.setattr(
        gcu_worker,
        "current_platform",
        SimpleNamespace(is_sleep_mode_available=lambda: True),
    )
    worker = _make_worker(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(enable_sleep_mode=False)
        )
    )

    with pytest.raises(AssertionError, match="one instance per process"):
        gcu_worker.WorkerGCU._maybe_get_memory_pool_context(worker, "weights")

    usage["value"] = 0
    assert (
        gcu_worker.WorkerGCU._maybe_get_memory_pool_context(worker, "weights")
        == "pool-context"
    )
    assert (
        gcu_worker.WorkerGCU._maybe_get_memory_pool_context(worker, "kv_cache")
        == "pool-context"
    )
    assert calls == ["weights", "kv_cache"]


def test_scoped_allocator_max_split_is_nullcontext():
    worker = _make_worker()
    context = gcu_worker.WorkerGCU._scoped_allocator_max_split(worker, 128)
    assert isinstance(context, nullcontext)


def test_compile_or_warm_up_model_computes_sizes_and_warms_sampler(monkeypatch):
    compilation_config = SimpleNamespace(
        mode=_CompilationMode.VLLM_COMPILE,
        backend="eager",
        compile_sizes=[1, 4, 16],
        cudagraph_mode=_CUDAGraphMode.PIECEWISE,
        cudagraph_capture_sizes=[4],
        get_compile_ranges=lambda: [_Range(8, 20), _Range(32, 48)],
        compilation_time=0.25,
        encoder_compilation_time=0.5,
    )
    worker = _make_worker(
        compilation_config=compilation_config,
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True, seed=7),
            compilation_config=compilation_config,
            kernel_config=SimpleNamespace(enable_jit_warmup=False),
        ),
    )

    times = gcu_worker.WorkerGCU.compile_or_warm_up_model(worker)

    runner = worker.model_runner
    warmup_sizes = [call[0][0] for call in runner.dummy_calls[:3]]
    assert warmup_sizes == [48, 16, 1]
    for args, kwargs in runner.dummy_calls[:3]:
        assert kwargs == {
            "skip_eplb": True,
            "remove_lora": False,
            "randomize_inputs": False,
        }
    assert runner.removed_loras == ["lora-config"]
    assert [worker] == _KERNEL_WARMUP_CALLS
    assert runner.capture_calls == 0

    sampler_call = runner.dummy_calls[3]
    assert sampler_call[0] == ()
    assert sampler_call[1]["num_tokens"] == 8
    assert sampler_call[1]["cudagraph_runtime_mode"] == _CUDAGraphMode.NONE
    assert runner.sampler_calls == [{"hidden_states": "last-hidden"}]
    assert _SEED_CALLS == [(7, (0,))]
    assert _GC_CALLS == ["freeze", "debug", "sync"]
    assert worker.jit_monitor_calls == ["activated"]
    assert times.language_model == 0.25
    assert times.encoder == 0.5


def test_compile_or_warm_up_model_warns_when_kernel_warmup_import_fails(
    monkeypatch,
):
    def _missing(_worker):
        raise ImportError("no native warmup")

    monkeypatch.setattr(gcu_worker, "kernel_warmup", _missing)
    worker = _make_worker()

    with _captured_logs(gcu_worker.logger) as stream:
        gcu_worker.WorkerGCU.compile_or_warm_up_model(worker)

    assert "kernel_warmup skipped: no native warmup" in stream.getvalue()
    assert worker.model_runner.dummy_calls[-1][1]["num_tokens"] == 8


@pytest.mark.parametrize(
    ("method", "argument", "expected", "base_record"),
    [
        ("determine_available_memory", None, "memory", "determine_available_memory"),
        ("sample_tokens", "grammar", "sampled", ("sample_tokens", "grammar")),
        ("execute_model", "scheduler", "executed", ("execute_model", "scheduler")),
    ],
)
def test_managed_inference_passthroughs(method, argument, expected, base_record):
    worker = _make_worker()

    assert getattr(gcu_worker.WorkerGCU, method)._managed is True
    if argument is None:
        result = getattr(gcu_worker.WorkerGCU, method)(worker)
    else:
        result = getattr(gcu_worker.WorkerGCU, method)(worker, argument)

    assert result == expected
    assert [method] == _MANAGED_CALLS
    assert base_record in _BASE_CALLS
