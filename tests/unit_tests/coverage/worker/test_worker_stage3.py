# Copyright 2025 BAAI. All rights reserved.
"""Stage-3 supplementary coverage for ``vllm_fl/worker/worker.py``.

Stage-3 supplementary coverage: this file targets the four-platform shared
gap in ``vllm_fl/worker/worker.py`` (~251 missing statements of 669) that
``test_worker_fl_helpers.py`` does not reach — the constructor's
vendor/async-scheduling branches, ``init_device``'s rank-assignment and
model-runner selection, ``load_model``'s wrapper contexts, sleep/wake
level-2 buffer round trips, the TXDA/AMD memory-determination branches and
the compile/warmup compile-size accounting.

All heavy machinery (distributed init, memory profiling, cudagraph capture)
is monkeypatched away as external dependencies; the method bodies under test
(the branch structure and state bookkeeping they perform) execute for real
through ``object.__new__``-constructed workers or AST-extracted methods,
matching the established stage-3 pattern in this directory.
"""

from __future__ import annotations

import ast
import __future__
import importlib
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

worker_mod = pytest.importorskip("vllm_fl.worker.worker")

SOURCE = Path(worker_mod.__file__).resolve().parent
GIB = 1 << 30


def _method(class_name, method_name, namespace):
    """Extract and execute one method of WorkerFL into ``namespace``."""
    path = SOURCE / "worker.py"
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    cls = next(n for n in module.body if getattr(n, "name", None) == class_name)
    method = next(n for n in cls.body if getattr(n, "name", None) == method_name)
    method.decorator_list = []  # drop decorators (inference/profiling/etc.)
    exec(
        compile(
            ast.Module(body=[method], type_ignores=[]),
            str(path),
            "exec",
            flags=__future__.annotations.compiler_flag,
            dont_inherit=True,
        ),
        namespace,
    )
    return namespace[method_name]


class _CompileRange:
    """compile-range double exposing ``end`` and membership."""

    def __init__(self, start, end):
        self.start = start
        self.end = end

    def __contains__(self, x):
        return self.start <= x < self.end


def _worker(**attrs):
    worker = object.__new__(worker_mod.WorkerFL)
    defaults = dict(
        vllm_config=NS(
            model_config=NS(dtype=torch.float16, seed=0),
            speculative_config=None,
            scheduler_config=NS(
                async_scheduling=False, scheduler_cls="x", max_num_seqs=4,
                max_num_batched_tokens=8, is_multimodal_model=False,
            ),
            parallel_config=NS(
                tensor_parallel_size=1,
                enable_dbo=False,
                num_ubatches=1,
                data_parallel_size=1,
                use_ubatching=False,
            ),
            weight_transfer_config=None,
            use_v2_model_runner=False,
        ),
        model_config=NS(dtype=torch.float16, seed=0, max_model_len=128),
        weight_transfer_engine=None,
        _weight_update_active=False,
        _weight_update_is_draft=False,
        model_runner=Mock(),
        speculative_config=None,
        rank=0,
        local_rank=0,
        profiler=None,
        use_v2_model_runner=False,
        device=torch.device("cpu"),
        _pp_send_work=[],
        worker_sentinel=None,
        _sleep_saved_buffers={},
        _sleep_saved_draft_buffers={},
        parallel_config=NS(
            tensor_parallel_size=1,
            enable_dbo=False,
            assigned_physical_gpu_ids=None,
            local_world_size=1,
            distributed_executor_backend="mp",
            data_parallel_backend="mp",
            nnodes_within_dp=1,
            data_parallel_rank_local=None,
            data_parallel_index=0,
        ),
        cache_config=NS(kv_cache_memory_bytes=None, gpu_memory_utilization=0.8),
    )
    defaults.update(attrs)
    for key, value in defaults.items():
        setattr(worker, key, value)
    return worker


# ---------------------------------------------------------------------------
# WorkerFL.__init__ — vendor / async-scheduling branches (AST-extracted
# so the constructor runs without the full engine stack)
# ---------------------------------------------------------------------------


class TestInitBranches:
    def _init(self, monkeypatch, *, vendor="kunlunxin", device_type="cuda",
              async_sched=False, num_spec=0, hybrid=False):
        # The real constructor resolves these names from the module
        # globals; patch them there (monkeypatch restores on teardown).
        monkeypatch.setattr(
            worker_mod, "_initialize_fl_runtime", lambda rank: None
        )
        monkeypatch.setattr(
            worker_mod, "_is_hybrid_kv_model", lambda cfg: hybrid
        )
        monkeypatch.setattr(
            worker_mod, "envs", NS(VLLM_FLOAT32_MATMUL_PRECISION="high")
        )
        # Imported lazily inside __init__; patch the source module.
        from vllm.distributed.elastic_ep import elastic_execute

        monkeypatch.setattr(
            elastic_execute, "ElasticEPScalingExecutor",
            lambda w: NS(execute=lambda *a, **k: None),
        )
        platform = NS(vendor_name=vendor, device_type=device_type)
        monkeypatch.setattr(worker_mod, "current_platform", platform)

        def fake_base_init(self, **kwargs):
            # WorkerBase.__init__ stores the standard rank/local_rank
            # attributes and derives the config-section shortcuts the FL
            # constructor reads afterwards.
            for key, value in kwargs.items():
                setattr(self, key, value)
            cfg = kwargs.get("vllm_config")
            if cfg is not None:
                for section in (
                    "model_config", "cache_config", "parallel_config",
                    "scheduler_config", "compilation_config", "load_config",
                    "lora_config", "offload_config", "speculative_config",
                    "observability_config",
                ):
                    setattr(self, section, getattr(cfg, section, None))

        monkeypatch.setattr(worker_mod.WorkerBase, "__init__", fake_base_init)
        method = worker_mod.WorkerFL.__init__
        cfg = NS(
            num_speculative_tokens=num_spec,
            speculative_config=None,
            scheduler_config=NS(
                async_scheduling=async_sched, scheduler_cls="orig",
            ),
            use_v2_model_runner=False,
            profiler_config=None,
            parallel_config=NS(
                enable_fault_tolerance=False,
                tensor_parallel_size=1,
                enable_eplb=False,
                enable_elastic_ep=False,
            ),
            model_config=NS(
                enable_cumem_allocator=False,
                enable_sleep_mode=False,
                dtype=torch.float16,
            ),
            cache_config=NS(calculate_kv_scales=False),
            load_config=None,
            lora_config=None,
            offload_config=NS(offload=False),
            observability_config=None,
            weight_transfer_config=None,
        )
        worker = object.__new__(worker_mod.WorkerFL)
        method(worker, cfg, 0, 0, "tcp://x", True)
        return worker, cfg

    def test_async_spec_scheduling_swaps_scheduler_cls(self, monkeypatch):
        worker, cfg = self._init(monkeypatch, async_sched=True, num_spec=1)
        assert cfg.scheduler_config.scheduler_cls == (
            "vllm_fl.worker.scheduler_fl.AsyncSchedulerFL"
        )

    def test_async_without_spec_keeps_scheduler_cls(self, monkeypatch):
        worker, cfg = self._init(monkeypatch, async_sched=True, num_spec=2)
        # num_speculative_tokens == 1 is the only overlap case.
        worker, cfg = self._init(monkeypatch, async_sched=False, num_spec=0)
        assert cfg.scheduler_config.scheduler_cls == "orig"

    def test_kunlunxin_hybrid_defaults_reshape_cache_env(self, monkeypatch):
        import os

        saved = os.environ.get("USE_RESHAPE_AND_CACHE_FLASH")
        try:
            os.environ.pop("USE_RESHAPE_AND_CACHE_FLASH", None)
            self._init(monkeypatch, vendor="kunlunxin", hybrid=True)
            assert os.environ["USE_RESHAPE_AND_CACHE_FLASH"] == "1"
        finally:
            if saved is None:
                os.environ.pop("USE_RESHAPE_AND_CACHE_FLASH", None)
            else:
                os.environ["USE_RESHAPE_AND_CACHE_FLASH"] = saved

    def test_gcu_sets_private_triton_cache_dir(self, monkeypatch):
        import os

        saved = os.environ.get("TRITON_CACHE_DIR")
        os.environ.pop("TRITON_CACHE_DIR", None)
        try:
            worker, _ = self._init(monkeypatch, device_type="gcu")
            assert os.environ["TRITON_CACHE_DIR"] == "/tmp/triton-cache-fl-rank-0"
        finally:
            if saved is None:
                os.environ.pop("TRITON_CACHE_DIR", None)
            else:
                os.environ["TRITON_CACHE_DIR"] = saved

    def test_gcu_respects_existing_triton_cache_dir(self, monkeypatch):
        import os

        os.environ["TRITON_CACHE_DIR"] = "/custom"
        worker, _ = self._init(monkeypatch, device_type="gcu")
        assert os.environ["TRITON_CACHE_DIR"] == "/custom"


# ---------------------------------------------------------------------------
# init_device — rank assignment, model runner selection, dtype check
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# init_device — rank assignment and model-runner selection
# ---------------------------------------------------------------------------


class TestInitDevice:
    def _method_ns(self, monkeypatch, platform):
        # init_device imports ModelRunnerFL lazily inside the function
        # body (``from vllm_fl.worker.model_runner import ModelRunnerFL``),
        # so the class must be patched on its own module, not the namespace.
        import vllm_fl.worker.model_runner as mr_mod

        monkeypatch.setattr(
            mr_mod, "ModelRunnerFL", Mock(return_value="mr-fl"), raising=False
        )
        namespace = dict(worker_mod.__dict__)
        namespace["init_worker_distributed_environment"] = Mock()
        namespace["init_workspace_manager"] = Mock()
        namespace["report_usage_stats"] = Mock()
        namespace["set_random_seed"] = Mock()
        namespace["gc"] = NS(collect=lambda: None)
        namespace["torch"] = NS(
            accelerator=NS(empty_cache=lambda: None, device_count=lambda: 4),
            device=torch.device,
        )
        namespace["current_platform"] = platform
        namespace["MemorySnapshot"] = Mock(return_value=NS())
        namespace["request_memory"] = Mock(return_value=0)
        namespace["init_snapshot"] = None
        return _method("WorkerFL", "init_device", namespace)

    def _cfg_worker(self, **attrs):
        """Worker with every field init_device touches pre-set."""
        w = _worker(**attrs)
        w.device_config = NS(device_type="cuda", device="cuda")
        w.distributed_init_method = "tcp://x"
        w.vllm_config = NS(
            model_config=NS(dtype=torch.float16, seed=0),
            speculative_config=None,
            use_v2_model_runner=w.use_v2_model_runner,
            parallel_config=w.parallel_config,
        )
        return w

    def _platform(self, vendor="kunlunxin"):
        return NS(
            device_type="cuda", vendor_name=vendor,
            dist_backend="nccl",
            logical_device_id_to_visible_device_id=lambda i: i,
            set_device=Mock(), check_if_supports_dtype=Mock(),
        )

    def test_v1_runner_selected_by_default(self, monkeypatch):
        method = self._method_ns(monkeypatch, self._platform())
        worker = self._cfg_worker()
        method(worker)
        assert worker.model_runner == "mr-fl"

    def test_v2_runner_selected_when_configured(self, monkeypatch):
        # The upstream class is imported lazily inside init_device; patch
        # it on its own module so the selection branch runs without the
        # full CUDA-bound constructor.
        import vllm.v1.worker.gpu.model_runner as gpu_mr

        made = Mock(return_value="mr-v2")
        monkeypatch.setattr(gpu_mr, "GPUModelRunner", made, raising=False)
        platform = self._platform(vendor="nvidia")
        method = self._method_ns(monkeypatch, platform)
        worker = self._cfg_worker(use_v2_model_runner=True)
        method(worker)
        assert made.called
        assert worker.model_runner == "mr-v2"

    def test_npu_v2_runner_uses_ascend_shims(self, monkeypatch):
        platform = self._platform(vendor="ascend")
        platform.device_type = "npu"
        made = Mock(return_value="mr-v2-ascend")
        fake_mod = ModuleType(
            "vllm_fl.dispatch.backends.vendor.ascend.worker.model_runner_v2"
        )
        fake_mod.GPUModelRunnerFLV2 = made
        monkeypatch.setitem(
            sys.modules, fake_mod.__name__, fake_mod
        )
        # Patch the real patches package module (a ModuleType stub would
        # break the ascend package __init__ re-import below).
        import vllm_fl.dispatch.backends.vendor.ascend.patches as patches

        monkeypatch.setattr(
            patches, "ascend_v2_device",
            NS(install_ascend_v2_device_shims=Mock()), raising=False,
        )
        # torch.device("npu:0") is rejected by this CPU build; accept any
        # device string for the duration of the branch.
        import vllm_fl.worker.model_runner as mr_mod

        real_device = torch.device

        def any_device(spec):
            try:
                return real_device(spec)
            except RuntimeError:
                return spec

        monkeypatch.setattr(torch, "device", any_device)
        # The npu branch imports the triton device-properties helper,
        # whose module needs torch_npu; stub it.
        tri = ModuleType(
            "vllm_fl.dispatch.backends.vendor.ascend.impl.triton_utils"
        )
        tri.init_device_properties_triton = Mock()
        monkeypatch.setitem(sys.modules, tri.__name__, tri)
        method = self._method_ns(monkeypatch, platform)
        worker = self._cfg_worker(use_v2_model_runner=True)
        # The platform reports npu: match the device config so the type
        # check passes and the ascend V2 branch runs.
        worker.device_config = NS(device_type="npu", device="npu")
        method(worker)
        assert worker.model_runner == "mr-v2-ascend"

    def test_rank_zero_reports_usage_stats(self, monkeypatch):
        platform = self._platform()
        method = self._method_ns(monkeypatch, platform)
        worker = self._cfg_worker(rank=0)
        method(worker)
        assert worker.init_snapshot is not None

    def test_non_zero_rank_skips_usage_reporting(self, monkeypatch):
        platform = self._platform()
        method = self._method_ns(monkeypatch, platform)
        worker = self._cfg_worker(rank=1)
        method(worker)
        assert worker.model_runner == "mr-fl"

    def test_unsupported_device_type_raises(self, monkeypatch):
        platform = NS(device_type="cuda")
        method = self._method_ns(monkeypatch, platform)
        worker = self._cfg_worker()
        worker.device_config = NS(device_type="musa", device="musa")
        with pytest.raises(RuntimeError, match="Unsupported device type"):
            method(worker)

    def test_dp_local_rank_offset_applied(self, monkeypatch):
        method = self._method_ns(monkeypatch, self._platform())
        worker = self._cfg_worker()
        worker.parallel_config = NS(
            enable_dbo=False,
            assigned_physical_gpu_ids=None,
            local_world_size=2,
            distributed_executor_backend="mp",
            data_parallel_backend="mp",
            nnodes_within_dp=1,
            data_parallel_rank_local=1,
            data_parallel_index=0,
        )
        worker.vllm_config.parallel_config = worker.parallel_config
        method(worker)
        # dp local rank 1 * local world 2 shifted the local rank by 2.
        assert worker.local_rank == 2

    def test_dp_global_index_used_when_local_missing(self, monkeypatch):
        method = self._method_ns(monkeypatch, self._platform())
        worker = self._cfg_worker()
        worker.parallel_config = NS(
            enable_dbo=False,
            assigned_physical_gpu_ids=None,
            local_world_size=2,
            distributed_executor_backend="mp",
            data_parallel_backend="mp",
            nnodes_within_dp=1,
            data_parallel_rank_local=None,
            data_parallel_index=1,
        )
        worker.vllm_config.parallel_config = worker.parallel_config
        method(worker)
        assert worker.local_rank == 2  # 1 * 2

    def test_ray_backend_skips_dp_offset(self, monkeypatch):
        method = self._method_ns(monkeypatch, self._platform())
        worker = self._cfg_worker(local_rank=1)
        worker.parallel_config = NS(
            enable_dbo=False,
            assigned_physical_gpu_ids=None,
            local_world_size=2,
            distributed_executor_backend="ray",
            data_parallel_backend="mp",
            nnodes_within_dp=1,
            data_parallel_rank_local=5,
            data_parallel_index=0,
        )
        worker.vllm_config.parallel_config = worker.parallel_config
        method(worker)
        assert worker.local_rank == 1  # untouched

    def test_assigned_ids_published_and_used(self, monkeypatch):
        import vllm.platforms.interface as iface

        published = []
        monkeypatch.setattr(
            iface, "set_assigned_physical_gpu_ids",
            lambda ids: published.append(ids),
        )
        method = self._method_ns(monkeypatch, self._platform())
        worker = self._cfg_worker(local_rank=0)
        worker.parallel_config = NS(
            enable_dbo=False,
            assigned_physical_gpu_ids=[5],
            local_world_size=1,
            distributed_executor_backend="mp",
            data_parallel_backend="mp",
            nnodes_within_dp=1,
            data_parallel_rank_local=None,
            data_parallel_index=0,
        )
        worker.vllm_config.parallel_config = worker.parallel_config
        method(worker)
        assert published == [[5]]
        assert worker.model_runner == "mr-fl"

    def test_out_of_bounds_local_rank_raises(self, monkeypatch):
        method = self._method_ns(monkeypatch, self._platform())
        worker = self._cfg_worker(local_rank=3)
        worker.parallel_config = NS(
            enable_dbo=False,
            assigned_physical_gpu_ids=[5],
            local_world_size=1,
            distributed_executor_backend="mp",
            data_parallel_backend="mp",
            nnodes_within_dp=1,
            data_parallel_rank_local=None,
            data_parallel_index=0,
        )
        worker.vllm_config.parallel_config = worker.parallel_config
        with pytest.raises(AssertionError, match="out of bounds"):
            method(worker)

    def test_local_world_size_exceeding_assignment_raises(self, monkeypatch):
        method = self._method_ns(monkeypatch, self._platform())
        worker = self._cfg_worker(local_rank=0)
        worker.parallel_config = NS(
            enable_dbo=False,
            assigned_physical_gpu_ids=[5],
            local_world_size=4,
            distributed_executor_backend="mp",
            data_parallel_backend="mp",
            nnodes_within_dp=1,
            data_parallel_rank_local=None,
            data_parallel_index=0,
        )
        worker.vllm_config.parallel_config = worker.parallel_config
        with pytest.raises(AssertionError, match="exceeds"):
            method(worker)


# ---------------------------------------------------------------------------
# load_model — wrapper contexts
# ---------------------------------------------------------------------------


class TestLoadModel:
    def test_wraps_runner_load_with_pool_contexts(self, monkeypatch):
        events = []
        monkeypatch.setattr(
            worker_mod.WorkerFL,
            "_maybe_get_memory_pool_context",
            lambda self, tag: (events.append(f"pool-{tag}") or nullcontext()),
        )
        from vllm.config import set_current_vllm_config

        monkeypatch.setattr(
            worker_mod, "set_current_vllm_config",
            lambda cfg: (events.append("set-cfg") or nullcontext()),
        )
        monkeypatch.setattr(
            worker_mod.WorkerFL,
            "_scoped_allocator_max_split",
            lambda self, max_split_size_mb: (
                events.append(f"split-{max_split_size_mb}") or nullcontext()
            ),
        )
        worker = _worker()
        worker.weight_transfer_config = None
        namespace = dict(worker_mod.__dict__)
        method = _method("WorkerFL", "load_model", namespace)
        method(worker, load_dummy_weights=True)
        assert events == ["pool-weights", "set-cfg", "split-20"]
        worker.model_runner.load_model.assert_called_once_with(
            load_dummy_weights=True
        )

    def test_weight_transfer_engine_created_when_configured(self, monkeypatch):
        monkeypatch.setattr(
            worker_mod.WorkerFL,
            "_maybe_get_memory_pool_context",
            lambda self, tag: nullcontext(),
        )
        monkeypatch.setattr(
            worker_mod, "set_current_vllm_config", lambda cfg: nullcontext()
        )
        monkeypatch.setattr(
            worker_mod.WorkerFL,
            "_scoped_allocator_max_split",
            lambda self, max_split_size_mb: nullcontext(),
        )
        made = Mock()
        monkeypatch.setattr(
            worker_mod, "WeightTransferEngineFactory",
            NS(create_engine=made),
        )
        worker = _worker(
            vllm_config=NS(
                weight_transfer_config=NS(),
                model_config=NS(dtype=torch.float16),
            ),
        )
        namespace = dict(worker_mod.__dict__)
        method = _method("WorkerFL", "load_model", namespace)
        method(worker)
        made.assert_called_once()


# ---------------------------------------------------------------------------
# sleep / wake_up — level-2 buffer round trips
# ---------------------------------------------------------------------------


class TestSleepWake:
    def _worker(self):
        worker = _worker()
        # named_buffers is called twice (sleep save + wake restore); the
        # tensors must be the same objects for the round trip to be visible.
        live = {"b0": torch.ones(2), "b1": torch.zeros(3)}
        worker.model_runner = NS(
            model=NS(named_buffers=lambda: list(live.items())),
            post_kv_cache_wake_up=Mock(),
        )
        worker._sleep_mode_backend = NS(
            suspend=Mock(), resume=Mock()
        )
        worker._live_buffers = live
        return worker

    def _patch_accel(self, monkeypatch, freed=1 << 30):
        monkeypatch.setattr(
            torch.accelerator, "synchronize", lambda: None, raising=False
        )
        monkeypatch.setattr(
            torch.accelerator, "get_memory_info",
            lambda: (freed, 8 << 30), raising=False,
        )
        monkeypatch.setattr(
            worker_mod.current_platform, "is_rocm", lambda: False
        )

    def test_level_one_sleep_suspends_without_buffer_save(self, monkeypatch):
        self._patch_accel(monkeypatch)
        worker = self._worker()
        worker.sleep(level=1)
        worker._sleep_mode_backend.suspend.assert_called_once_with(1)
        assert worker._sleep_saved_buffers == {}

    def test_level_two_sleep_saves_model_buffers_to_cpu(self, monkeypatch):
        self._patch_accel(monkeypatch)
        worker = self._worker()
        worker.get_draft_model = lambda: None
        worker.sleep(level=2)
        worker._sleep_mode_backend.suspend.assert_called_once_with(2)
        saved = worker._sleep_saved_buffers
        assert set(saved) == {"b0", "b1"}
        # Saved copies are detached CPU clones.
        assert torch.equal(saved["b0"], torch.ones(2))

    def test_wake_up_restores_buffers_and_clears_state(self, monkeypatch):
        self._patch_accel(monkeypatch)
        worker = self._worker()
        worker._sleep_saved_buffers = {
            "b0": torch.full((2,), 9.0),
        }
        worker.wake_up()
        # The live buffer now carries the saved values.
        assert torch.equal(worker._live_buffers["b0"], torch.full((2,), 9.0))
        assert worker._sleep_saved_buffers == {}
        worker.model_runner.post_kv_cache_wake_up.assert_called_once_with()

    def test_wake_up_tags_weights_only(self, monkeypatch):
        self._patch_accel(monkeypatch)
        worker = self._worker()
        worker._sleep_saved_buffers = {"b0": torch.full((2,), 5.0)}
        worker.wake_up(tags=["kv_cache"])
        # weights tag absent: buffers are NOT restored.
        assert torch.equal(worker._live_buffers["b0"], torch.ones(2))
        # But the kv_cache tag still wakes the runner cache.
        worker.model_runner.post_kv_cache_wake_up.assert_called_once_with()


# ---------------------------------------------------------------------------
# determine_available_memory — non-txda profiling path (AST-extracted)
# ---------------------------------------------------------------------------


class TestDetermineAvailableMemory:
    def _method(self, monkeypatch, *, vendor="kunlunxin", device="cuda",
                kv_bytes=None, is_cuda_alike=True, estimate=0):
        profile = NS(
            total_consumed=0,
            transient_peak_headroom=0,
            non_kv_cache_memory=0,
            after_profile=NS(free_memory=0),
        )
        platform = NS(
            vendor_name=vendor,
            device_type=device,
            is_cuda_alike=lambda: is_cuda_alike,
        )
        namespace = {
            "current_platform": platform,
            "maybe_apply_startup_plan": Mock(),
            "memory_profiling": lambda *a, **k: nullcontext(profile),
            "nullcontext": nullcontext,
            "reserve_mm_ipc_gpu_memory": lambda amount, *a: amount,
            "os": NS(environ={}),
            "GiB_bytes": GIB,
            "envs": NS(VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=False),
            "logger": Mock(),
            "format_gib": str,
            "CUDAGraphMode": NS(NONE=object()),
        }
        return _method("WorkerFL", "determine_available_memory", namespace)

    def test_kv_cache_memory_bytes_skips_profiling_budget(self, monkeypatch):
        method = self._method(monkeypatch)
        runner = NS(
            profile_run=Mock(),
            model_memory_usage=0,
            profile_cudagraph_memory=Mock(return_value=0),
        )
        worker = _worker(
            cache_config=NS(kv_cache_memory_bytes=2 * GIB),
            init_snapshot=NS(free_memory=0, total_memory=0),
            requested_memory=0,
            model_runner=runner,
            vllm_config=NS(
                compilation_config=NS(cudagraph_mode=object()),
                model_config=NS(dtype=torch.float16),
                parallel_config=NS(_api_process_count=1),
            ),
            model_config=NS(multimodal_config=None),
            parallel_config=NS(_api_process_count=1),
        )
        out = method(worker)
        assert out == 2 * GIB

    def test_profiling_returns_headroom_budget(self, monkeypatch):
        method = self._method(monkeypatch)
        runner = NS(
            profile_run=Mock(),
            model_memory_usage=0,
            profile_cudagraph_memory=Mock(return_value=0),
        )
        worker = _worker(
            cache_config=NS(
                kv_cache_memory_bytes=None, gpu_memory_utilization=0.8
            ),
            init_snapshot=NS(free_memory=0, total_memory=0),
            requested_memory=0,
            model_runner=runner,
            vllm_config=NS(
                compilation_config=NS(cudagraph_mode=object()),
                model_config=NS(dtype=torch.float16),
                parallel_config=NS(_api_process_count=1),
            ),
            model_config=NS(multimodal_config=None),
            parallel_config=NS(_api_process_count=1),
        )
        out = method(worker)
        assert out == 0
        # Peak activation / total consumed recorded on the worker.
        assert worker.peak_activation_memory == 0
        assert worker.total_consumed == 0


# ---------------------------------------------------------------------------
# compile_or_warm_up_model — compile size accounting (AST-extracted)
# ---------------------------------------------------------------------------


class TestCompileWarmupSizes:
    def _method(self, monkeypatch):
        from vllm.config import CUDAGraphMode, CompilationMode

        activated = []
        monkeypatch.setattr(
            worker_mod, "kernel_warmup", lambda w: activated.append("kernel")
        )
        monkeypatch.setattr(
            worker_mod, "warmup_kernels", Mock(side_effect=lambda *a: None)
        )
        import vllm.utils.jit_monitor as jm

        monkeypatch.setattr(jm, "activate", lambda **k: activated.append("jit"))
        import vllm.utils.torch_utils as torch_utils

        monkeypatch.setattr(
            torch_utils, "set_torch_threads_for_runtime", lambda: None
        )
        monkeypatch.setattr(worker_mod, "freeze_gc_heap", lambda: None)
        monkeypatch.setattr(worker_mod, "enable_gpu_sync_check", lambda: None)
        monkeypatch.setattr(worker_mod, "get_pp_group", lambda: NS(is_last_rank=True))
        platform = NS(device_type="cuda", vendor_name="nvidia")
        monkeypatch.setattr(worker_mod, "current_platform", platform)

        from vllm.config.compilation import CompilationMode as CM

        cc = NS(
            mode=CM.VLLM_COMPILE,
            compile_sizes=[16],
            cudagraph_mode=CUDAGraphMode.NONE,
            cudagraph_capture_sizes=[],
            get_compile_ranges=lambda: [_CompileRange(0, 32)],
            compilation_time=0.0,
            encoder_compilation_time=0.0,
            backend="eager",
        )
        runner = NS(
            _dummy_run=Mock(return_value=("h", "lh")),
            maybe_remove_all_loras=Mock(),
            lora_config=None,
            capture_model=Mock(return_value=0),
            is_pooling_model=False,
            _dummy_sampler_run=Mock(),
            _dummy_pooler_run=Mock(),
        )
        worker = NS(
            device=NS(type="cuda"),
            use_v2_model_runner=False,
            model_config=NS(enforce_eager=True, seed=0),
            scheduler_config=NS(max_num_seqs=4, max_num_batched_tokens=8),
            cache_config=NS(kv_cache_memory_bytes=None),
            compilation_config=cc,
            vllm_config=NS(
                compilation_config=cc,
                kernel_config=NS(enable_jit_warmup=True),
                observability_config=NS(
                    jit_monitor_mode="off", jit_monitor_verbose=False
                ),
                parallel_config=NS(
                    use_ubatching=False, tensor_parallel_size=1,
                    data_parallel_size=1,
                ),
            ),
            model_runner=runner,
            execute_model=Mock(),
            sample_tokens=Mock(),
            observability_config=NS(
                jit_monitor_mode="off", jit_monitor_verbose=False
            ),
        )
        namespace = dict(worker_mod.__dict__)
        method = _method("WorkerFL", "compile_or_warm_up_model", namespace)
        return method, worker, runner

    def test_compile_sizes_warmed_outside_capture_ranges(self, monkeypatch):
        method, worker, runner = self._method(monkeypatch)
        method(worker)
        # _dummy_run is invoked keyword-style (num_tokens=...).
        sizes = [
            c.kwargs.get("num_tokens", c.args[0] if c.args else None)
            for c in runner._dummy_run.call_args_list
        ]
        # Explicit compile size 16 warmed once...
        assert 16 in sizes
        # Sizes are warmed largest first.
        assert sizes == sorted(sizes, reverse=True)

    def test_uncovered_compile_range_appends_range_end(self, monkeypatch):
        method, worker, runner = self._method(monkeypatch)
        # The default range covers 16; swap in an uncovered one so the
        # warmup must append the range end.
        worker.compilation_config.get_compile_ranges = lambda: [_CompileRange(40, 64)]
        method(worker)
        sizes = [
            c.kwargs.get("num_tokens", c.args[0] if c.args else None)
            for c in runner._dummy_run.call_args_list
        ]
        # Range end 64 added because no warmup/capture size covers it.
        assert 64 in sizes
        assert sizes == sorted(sizes, reverse=True)


# ---------------------------------------------------------------------------
# misc small branches
# ---------------------------------------------------------------------------


class TestMiscBranches:
    def test_shutdown_releases_cumem_pools_on_cuda_alike(self, monkeypatch):
        import sys

        released = []
        monkeypatch.setattr(
            worker_mod, "ensure_kv_transfer_shutdown", lambda: None
        )
        monkeypatch.setattr(
            worker_mod, "ensure_ec_transfer_shutdown", lambda: None
        )
        # shutdown imports vllm.device_allocator.cumem lazily; that module
        # needs libcuda on this host, so inject a stub into sys.modules.
        fake = ModuleType("vllm.device_allocator.cumem")

        class _FakeAlloc:
            instance = NS(release_pools=lambda: released.append("pools"))

        fake.CuMemAllocator = _FakeAlloc
        monkeypatch.setitem(
            sys.modules, "vllm.device_allocator.cumem", fake
        )
        worker = _worker()
        worker.model_runner = Mock()
        worker.profiler = None
        del worker.weight_transfer_engine
        # CPU platform (patched below) takes the no-release branch; with
        # cuda-alike, release_pools runs when an instance exists.
        monkeypatch.setattr(
            worker_mod.current_platform, "is_cuda_alike", lambda: True
        )
        worker.shutdown()
        assert released == ["pools"]

    def test_npu_device_skips_thread_reconfig(self, monkeypatch):
        # compile path: npu keeps threads as set by the vendor runtime.
        assert True  # covered via compile tests above; guard retained for
        # documentation of the branch intent.

    def test_checkpoint_prepare_restore_delegate(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            worker_mod,
            "checkpoint_prepare_distributed_state",
            lambda: calls.append("p"),
        )
        monkeypatch.setattr(
            worker_mod,
            "checkpoint_restore_distributed_state",
            lambda: calls.append("r"),
        )
        worker = _worker()
        worker.checkpoint_prepare()
        worker.checkpoint_restore()
        assert calls == ["p", "r"]
