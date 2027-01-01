# Copyright (c) 2025 BAAI. All rights reserved.
# Adapted from https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/v1/worker/gpu_worker.py
# Below is the original copyright:
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A GPU worker class adapted for the FL out-of-tree platform."""

# Re-publish vLLM v0.28 helpers that were removed in v0.32 before any vllm
# module that uses them is imported. The V2 path loads this module directly,
# so the shim installed by model_runner.py is not guaranteed to be in place.
# The shim is idempotent and a no-op when the installed vLLM ships the names.
from vllm_fl.patches.worker_symbols_032 import apply_worker_symbols_032

apply_worker_symbols_032()

import gc
import os
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from datetime import timedelta
from types import NoneType
from typing import TYPE_CHECKING, Any

import regex as re
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.config.compilation import CompilationMode
from vllm.device_allocator import get_mem_allocator_instance
from vllm.distributed import (
    ensure_model_parallel_initialized,
    init_distributed_environment,
    set_custom_all_reduce,
)
from vllm.distributed.ec_transfer import (
    ensure_ec_transfer_initialized,
    ensure_ec_transfer_shutdown,
)
from vllm.distributed.eplb.eplb_utils import override_envs_for_eplb
from vllm.distributed.kv_transfer import (
    ensure_kv_transfer_initialized,
    ensure_kv_transfer_shutdown,
    get_kv_transfer_group,
    has_kv_transfer_group,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
)
from vllm.distributed.parallel_state import (
    Handle,
    checkpoint_prepare_distributed_state,
    checkpoint_restore_distributed_state,
    get_pp_group,
    get_tp_group,
)
from vllm.distributed.weight_transfer import (
    WeightTransferEngine,
    WeightTransferEngineFactory,
)
from vllm.logger import init_logger

# FL: vLLM >= 0.28 removed userbuffer comm-GEMM overlap; tolerate its absence.
try:  # pragma: no cover - vLLM version compat
    from vllm.distributed.parallel_state import (
        prepare_communication_buffer_for_model as _prepare_comm_buffer,
    )
except ImportError:  # vLLM >= 0.28 dropped the symbol

    def _prepare_comm_buffer(*args, **kwargs):
        return None


from vllm.lora.request import LoRARequest
from vllm.model_executor.model_loader import TensorizerLoader
from vllm.model_executor.warmup.kernel_warmup import kernel_warmup
from vllm.multimodal.gpu_ipc_memory import reserve_mm_ipc_gpu_memory
from vllm.platforms import current_platform
from vllm.profiler.wrapper import (
    CudaProfilerWrapper,
    ProtonProfilerWrapper,
    TorchProfilerWrapper,
)
from vllm.sequence import IntermediateTensors
from vllm.tasks import SupportedTask
from vllm.tracing import instrument
from vllm.utils.gc_utils import freeze_gc_heap, maybe_attach_gc_debug_callback
from vllm.utils.gpu_sync_debug import enable_gpu_sync_check, with_gpu_sync_check
from vllm.utils.mem_constants import GiB_bytes
from vllm.utils.mem_utils import MemorySnapshot, format_gib, memory_profiling
from vllm.utils.torch_utils import set_random_seed, set_torch_threads_for_runtime
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    DraftTokenIds,
    ModelRunnerOutput,
)
from vllm.v1.utils import compute_iteration_details, report_usage_stats
from vllm.v1.worker.gpu.warmup import warmup_kernels
from vllm.v1.worker.sentinel.gpu_worker_sentinel import WorkerSentinel
from vllm.v1.worker.startup_plan import (
    maybe_apply_startup_plan,
    maybe_save_startup_plan,
)
from vllm.v1.worker.utils import request_memory
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase
from vllm.v1.worker.workspace import init_workspace_manager

from vllm_fl.dispatch.io_common import managed_inference_mode
from vllm_fl.worker.runtime import _initialize_fl_runtime

logger = init_logger(__name__)


def _num_workspace_lanes(vllm_config: VllmConfig, use_v2_model_runner: bool) -> int:
    spec_config = vllm_config.speculative_config
    return (
        2
        if use_v2_model_runner and spec_config is not None and spec_config.use_dspark()
        else 1
    )


_CUDA_TO_MUSA_FOR_V2 = {
    "Stream": "Stream",
    "Event": "Event",
    "stream": "stream",
    "current_stream": "current_stream",
    "set_stream": "set_stream",
    "graph": "graph",
    "CUDAGraph": "MUSAGraph",
    "current_blas_handle": "current_blas_handle",
    "synchronize": "synchronize",
    "set_device": "set_device",
    "current_device": "current_device",
    "device_count": "device_count",
    "device": "device",
    "device_of": "device_of",
    "get_device_properties": "get_device_properties",
    "_get_device_properties": "get_device_properties",
}


def _distinct_cuda_alias(name: str, impl):
    """Keep ``torch.cuda.<name>`` a distinct object from its accelerator alias.

    torch >= 2.12 registers ``torch.accelerator.synchronize`` and
    ``torch.cuda.synchronize`` (likewise ``current_stream``) in one Dynamo
    handler table keyed by the function object and asserts that no function is
    registered twice (``torch/_dynamo/variables/torch.py``).  The MUSA
    accelerator patch already points ``torch.accelerator.synchronize`` at
    ``torch_musa.synchronize``, so binding that same object to
    ``torch.cuda.synchronize`` aborts every ``torch.compile`` with
    ``Handler already registered``.  Return a thin per-name wrapper in that
    case so both names stay callable and distinct (issue #857).

    Remove this together with ``_install_v2_runner_compat``.
    """
    accelerator = getattr(torch, "accelerator", None)
    if accelerator is None or getattr(accelerator, name, None) is not impl:
        return impl

    def _vendor_alias(*args, **kwargs):
        return impl(*args, **kwargs)

    _vendor_alias.__name__ = getattr(impl, "__name__", name)
    return _vendor_alias


def _install_v2_runner_compat() -> None:
    """Adapt the upstream V2 runner internals to torch_musa.

    torch_musa is built against a CUDA-less torch, so every ``torch.cuda``
    attribute the V2 runner drives is a stub that raises "PyTorch was compiled
    without CUDA support". Bind the names the V2 runner actually uses to their
    ``torch.musa`` counterparts, and force the explicit-copy buffer path
    because MUSA can pin host memory but cannot map it into the device address
    space.

    ``torch.cuda.is_available`` is deliberately left untouched:
    ``torch._dynamo`` consults it and would then save CUDA RNG state through
    the stubbed ``_lazy_init``.

    Remove this once the torch_musa build, or upstream vLLM, routes the V2
    runner through the vendor device abstraction.
    """
    musa = getattr(torch, "musa", None)
    if musa is None:
        return
    try:
        if torch.cuda.is_available():
            return
    except Exception:
        # torch_musa raises instead of returning False on some builds; a
        # raising stub means CUDA is unusable, so fall through to MUSA.
        pass

    for cuda_name, musa_name in _CUDA_TO_MUSA_FOR_V2.items():
        impl = getattr(musa, musa_name, None)
        if impl is not None:
            setattr(torch.cuda, cuda_name, _distinct_cuda_alias(cuda_name, impl))

    from vllm.v1.worker.gpu import buffer_utils

    buffer_utils.is_uva_available = lambda: False

    _install_v2_dispatch_warmup()


def _install_v2_dispatch_warmup() -> None:
    """Resolve every dispatch op before the first compiled V2 forward.

    The V2 runner traces the model forward with ``fullgraph=True``, so Dynamo
    cannot fall back to eager for the per-op dispatcher.  ``CachedOp`` only
    caches after its first lookup, and the lookup path (process lock, PID
    check, policy epoch, registry scan) is not traceable.  Warm the cache on
    the first dummy run, which is where vLLM triggers compilation.

    Remove this together with ``_install_v2_runner_compat``.
    """
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    if getattr(GPUModelRunner._dummy_run, "_fl_dispatch_warmup", False):
        return

    orig_dummy_run = GPUModelRunner._dummy_run
    warmed = False

    def _dummy_run_with_dispatch_warmup(self, *args, **kwargs):
        nonlocal warmed
        if not warmed:
            warmed = True
            from vllm_fl.dispatch import warmup_cached_ops

            warmup_cached_ops()
        return orig_dummy_run(self, *args, **kwargs)

    _dummy_run_with_dispatch_warmup._fl_dispatch_warmup = True
    GPUModelRunner._dummy_run = _dummy_run_with_dispatch_warmup


def _normalize_process_group_backend(backend: str) -> str:
    """Return the torch.distributed backend for the active platform."""
    if current_platform.device_type == "ptpu" and backend in {"flagcx", "nccl"}:
        return "pccl"
    if current_platform.device_type == "npu" and backend == "flagcx":
        # CommunicatorFL uses FlagCX for tensor-parallel collectives; torch
        # process groups still use the NPU's native backend.
        return "hccl"
    if backend == "flagcx" and getattr(current_platform, "vendor_name", None) == "amd":
        # Keep Torch process groups on RCCL. CommunicatorFL submits TP
        # collectives to FlagCX directly, including during HIP graph capture.
        return "nccl"
    return backend


if TYPE_CHECKING:
    from vllm.device_allocator.sleep_mode_backend import SleepModeBackend
    from vllm.model_executor.model_loader.tensorizer import TensorizerConfig
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner


def _is_hybrid_kv_model(vllm_config: VllmConfig) -> bool:
    """Whether the model mixes linear-attention layers with full attention.

    Kunlunxin stores the attention KV cache of such models (Qwen3-Next /
    Qwen3.5 / Qwen3.6) in the fused ``[2, blocks, ...]`` layout that only the
    fused paged write path fills correctly.
    """
    cache_config = getattr(vllm_config, "cache_config", None)
    if getattr(cache_config, "mamba_cache_mode", "none") in ("align", "all"):
        return True
    model_config = getattr(vllm_config, "model_config", None)
    try:
        if getattr(model_config, "is_hybrid", False):
            return True
    except Exception:
        # Some model configs cannot resolve is_hybrid before initialization.
        # Fall back to inspecting the Hugging Face layer types below.
        pass
    hf_config = getattr(model_config, "hf_text_config", None)
    layer_types = getattr(hf_config, "layer_types", None) or ()
    return any(layer_type != "full_attention" for layer_type in layer_types)


def _apply_worker_vendor_patches() -> None:
    """Apply patches that must execute inside every worker process."""
    if getattr(current_platform, "vendor_name", "") != "iluvatar":
        return
    try:
        from vllm_fl.dispatch.backends.vendor.iluvatar.iluvatar import (
            patch_sampler_compile_for_iluvatar,
            patch_torch_inductor_for_iluvatar,
        )

        patch_torch_inductor_for_iluvatar()
        patch_sampler_compile_for_iluvatar()
    except Exception as exc:
        logger.warning("Iluvatar worker patch failed: %s", exc)


class AsyncIntermediateTensors(IntermediateTensors):
    """IntermediateTensors with lazy comm synchronization"""

    def __init__(
        self,
        tensors: dict[str, torch.Tensor],
        comm_handles: list[Handle] | None = None,
        comm_postprocess: list[Callable[[], None]] | None = None,
    ) -> None:
        super().__init__(tensors)
        self._comm_handles = comm_handles
        self._comm_postprocess = comm_postprocess
        self._comm_waited = False

    def wait_for_comm(self) -> None:
        if self._comm_waited:
            return
        if self._comm_handles:
            for handle in self._comm_handles:
                handle.wait()
        if self._comm_postprocess:
            for fn in self._comm_postprocess:
                fn()
        self._comm_waited = True

    def __getattribute__(self, name: str):
        # ensure `.tensors` is ready before use
        if name == "tensors" and not object.__getattribute__(self, "_comm_waited"):
            object.__getattribute__(self, "wait_for_comm")()
        return object.__getattribute__(self, name)


class WorkerFL(WorkerBase):
    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
    ):
        # GCU (Enflame): the torch_gcu Triton build JIT-compiles flag_gems
        # kernels inside spawned workers; when every rank shares the default
        # Triton cache directory, concurrent compilation of the same kernel
        # can deadlock on the cache file locks. Give each rank its own cache
        # directory unless the operator overrode it.
        if current_platform.device_type == "gcu" and not os.environ.get(
            "TRITON_CACHE_DIR"
        ):
            os.environ["TRITON_CACHE_DIR"] = f"/tmp/triton-cache-fl-rank-{rank}"

        if (
            vllm_config.num_speculative_tokens == 1
            and vllm_config.scheduler_config.async_scheduling
        ):
            vllm_config.scheduler_config.scheduler_cls = (
                "vllm_fl.worker.scheduler_fl.AsyncSchedulerFL"
            )

        super().__init__(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=is_driver_worker,
        )
        # Follow the upstream selection (V2 unless the config or the platform
        # rules it out). Vendors that only ship the V1 ModelRunnerFL reject V2
        # in PlatformFL.check_and_update_config, so the value seen here is
        # already the runner this process is going to build.
        self.use_v2_model_runner = vllm_config.use_v2_model_runner

        # Hybrid models (mamba/linear attention + full attention) keep the
        # attention KV cache in the fused [2, blocks, ...] layout on Kunlunxin.
        # Writing it through the split reshape_and_cache path drops each token
        # into the *previous* block, so the first decode step reads a block that
        # was never written: the logits come out entirely NaN and sampling
        # degenerates to token id 0 ("!" in the Qwen tokenizer) right after one
        # correct token.  The fused paged write path already exists behind
        # USE_RESHAPE_AND_CACHE_FLASH; default it on for such models.
        if getattr(
            current_platform, "vendor_name", ""
        ) == "kunlunxin" and _is_hybrid_kv_model(vllm_config):
            os.environ.setdefault("USE_RESHAPE_AND_CACHE_FLASH", "1")

        from vllm_fl.models.qwen3_vl_embedding import use_text_profile

        self._defer_embedding_aten = use_text_profile(vllm_config, current_platform)
        _initialize_fl_runtime(self.rank, defer_aten=self._defer_embedding_aten)

        # configure float32 matmul precision according to vLLM env.
        precision = envs.VLLM_FLOAT32_MATMUL_PRECISION
        torch.set_float32_matmul_precision(precision)

        from vllm.distributed.elastic_ep.elastic_execute import ElasticEPScalingExecutor

        self.elastic_ep_executor = ElasticEPScalingExecutor(self)
        self.worker_sentinel: WorkerSentinel | None = None
        if self.parallel_config.enable_fault_tolerance:
            self.worker_sentinel = WorkerSentinel(worker=self)
        # Buffers saved before sleep
        self._sleep_saved_buffers: dict[str, torch.Tensor] = {}
        self._sleep_saved_draft_buffers: dict[str, torch.Tensor] = {}

        # Weight transfer engine is created in `load_model` once the model
        # is available, since the engine needs a reference to the model.
        self.weight_transfer_engine: WeightTransferEngine | None = None
        self._weight_update_active = False
        self._weight_update_is_draft = False

        # Worker profiler. Enabled and configured through profiler_config.
        # Profiler wrapper is created lazily in profile() when start is called,
        # so we have all the information needed for proper trace naming.
        self.profiler: Any | None = None
        self.profiler_config = vllm_config.profiler_config

        # pending non-blocking PP send work from the previous iteration
        self._pp_send_work: list[Handle] = []

        # Resolved lazily on first sleep/wake; persists worker-process state.
        self._sleep_mode_backend: SleepModeBackend | None = None

    def _get_sleep_mode_backend(self) -> "SleepModeBackend":
        if self._sleep_mode_backend is None:
            from vllm.device_allocator.sleep_mode_backend import (
                SleepModeBackendFactory,
            )

            self._sleep_mode_backend = SleepModeBackendFactory.create_backend(
                self.vllm_config.model_config
            )
        return self._sleep_mode_backend

    def sleep(self, level: int = 1) -> None:
        torch.accelerator.synchronize()
        free_bytes_before_sleep = torch.accelerator.get_memory_info()[0]

        # Save the buffers before level 2 sleep
        if level == 2:
            model = self.model_runner.model
            self._sleep_saved_buffers = {
                name: buffer.cpu().clone() for name, buffer in model.named_buffers()
            }
            draft = self.get_draft_model()
            if draft is not None:
                self._sleep_saved_draft_buffers = {
                    name: buffer.cpu().clone() for name, buffer in draft.named_buffers()
                }

        self._get_sleep_mode_backend().suspend(level)

        torch.accelerator.synchronize()
        deadline = time.monotonic() + (5.0 if current_platform.is_rocm() else 0)
        while True:
            free_bytes_after_sleep, total = torch.accelerator.get_memory_info()
            freed_bytes = free_bytes_after_sleep - free_bytes_before_sleep
            if freed_bytes >= 0 or time.monotonic() >= deadline:
                break
            time.sleep(0.1)

        used_bytes = total - free_bytes_after_sleep
        assert freed_bytes >= 0, "Memory usage increased after sleeping."
        logger.info(
            "Sleep mode freed %s GiB memory, %s GiB memory is still in use.",
            format_gib(freed_bytes),
            format_gib(used_bytes),
        )

    def wake_up(self, tags: list[str] | None = None) -> None:
        self._get_sleep_mode_backend().resume(tags)

        # Restore the buffers after level 2 sleep
        wake_weights = tags is None or "weights" in tags
        if wake_weights and len(self._sleep_saved_buffers):
            model = self.model_runner.model
            for name, buffer in model.named_buffers():
                if name in self._sleep_saved_buffers:
                    buffer.data.copy_(self._sleep_saved_buffers[name].data)
            self._sleep_saved_buffers = {}

        if wake_weights and len(self._sleep_saved_draft_buffers):
            draft = self.get_draft_model()
            if draft is not None:
                for name, buffer in draft.named_buffers():
                    if name in self._sleep_saved_draft_buffers:
                        buffer.data.copy_(self._sleep_saved_draft_buffers[name].data)
            self._sleep_saved_draft_buffers = {}

        if tags is None or "kv_cache" in tags:
            self.model_runner.post_kv_cache_wake_up()

    def checkpoint_prepare(self) -> None:
        checkpoint_prepare_distributed_state()

    def checkpoint_restore(self) -> None:
        checkpoint_restore_distributed_state()

    def _maybe_get_memory_pool_context(self, tag: str) -> AbstractContextManager:
        # Ascend allocates weights and KV cache through torch_npu. The empty
        # vLLM build has no CuMem sleep-mode allocator.
        if current_platform.device_type == "npu":
            return nullcontext()

        if (
            current_platform.is_cuda_alike()
            and not self.vllm_config.model_config.enable_cumem_allocator
        ):
            return nullcontext()

        if (
            current_platform.is_xpu()
            and not self.vllm_config.model_config.enable_sleep_mode
        ):
            return nullcontext()

        if current_platform.is_cpu():
            return nullcontext()

        # Backends without sleep-mode support use ordinary allocations when
        # sleep is disabled. Keep explicit sleep requests on the allocator
        # path so unsupported backends still report an error.
        if (
            not current_platform.is_sleep_mode_available()
            and not self.vllm_config.model_config.enable_sleep_mode
        ):
            return nullcontext()

        allocator = get_mem_allocator_instance()
        if tag == "weights":
            assert allocator.get_current_usage() == 0, (
                "CuMem allocator can only be used for one instance per process."
            )
        return allocator.use_memory_pool(tag=tag)

    @contextmanager
    def _scoped_allocator_max_split(self, max_split_size_mb: int):
        """Temporarily set max_split_size_mb to reduce allocator fragmentation at the
        cost of more cudaMalloc calls (negligible in practice). Restores the original
        value on exit."""
        if not current_platform.is_cuda():
            yield
            return

        conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
        match = re.search(r"max_split_size_mb:(\d+)", conf)
        original_value = match.group(1) if match else None

        torch._C._accelerator_setAllocatorSettings(
            f"max_split_size_mb:{max_split_size_mb}"
        )
        try:
            yield
        finally:
            # PyTorch defaults to SIZE_MAX (no limit).
            _SIZE_MAX_MB = (2**64 - 1) // (1024 * 1024)
            restore = original_value if original_value else str(_SIZE_MAX_MB)
            torch._C._accelerator_setAllocatorSettings(f"max_split_size_mb:{restore}")

    @instrument(span_name="Init device")
    def init_device(self):
        _apply_worker_vendor_patches()
        self._slot_observer = None
        slot_dir = os.environ.get("VLLM_FL_QWEN3_SLOT_DIR")
        if slot_dir and self.rank == 0 and self._defer_embedding_aten:
            from vllm_fl.models.qwen3_vl_embedding_slots import SlotObserver

            self._slot_observer = SlotObserver(slot_dir)
        if self.device_config.device_type == current_platform.device_type:
            # This env var set by Ray causes exceptions with graph building.
            os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)
            parallel_config = self.parallel_config
            # vLLM slices physical IDs for non-CUDA-like platforms per DP rank.
            # A local rank already indexes into this slice. A full device list
            # (e.g. CUDA --device-ids) still requires the DP offset.
            assigned_ids = parallel_config.assigned_physical_gpu_ids
            local_world_size = parallel_config.local_world_size
            rank_slice_assigned = (
                assigned_ids is not None and len(assigned_ids) == local_world_size
            )
            if (
                not rank_slice_assigned
                and parallel_config.distributed_executor_backend
                not in ("ray", "external_launcher")
                and parallel_config.data_parallel_backend != "ray"
                and parallel_config.nnodes_within_dp == 1
            ):
                # Use local DP rank if available, otherwise use global DP rank.
                dp_local_rank = self.parallel_config.data_parallel_rank_local
                if dp_local_rank is None:
                    dp_local_rank = self.parallel_config.data_parallel_index

                self.local_rank += dp_local_rank * local_world_size

            # Publish the logical-to-physical mapping for topology queries
            # such as NIC affinity and P2P checks.
            if assigned_ids is not None:
                from vllm.platforms.interface import set_assigned_physical_gpu_ids

                set_assigned_physical_gpu_ids(assigned_ids)
                assert self.local_rank < len(assigned_ids), (
                    f"local_rank {self.local_rank} is out of bounds for "
                    f"assigned_physical_gpu_ids {assigned_ids}"
                )
                # NOTE(patch pr45026): local_world_size is derived from
                # parallel_config.nnodes, which is only set for the "mp"
                # multi-node backend. With the "ray"/"external_launcher"
                # backends nnodes stays 1, so local_world_size collapses to
                # the full world_size and this check wrongly fires on
                # cross-node deployments. assigned_physical_gpu_ids is already
                # per-node and the local_rank bound above fully validates the
                # mapping for these backends, so skip the check for them.
                if parallel_config.distributed_executor_backend not in (
                    "ray",
                    "external_launcher",
                ):
                    assert local_world_size <= len(assigned_ids), (
                        f"local_world_size ({local_world_size})"
                        " exceeds assigned_physical_gpu_ids count "
                        f"({len(assigned_ids)})"
                    )
            else:
                assert self.local_rank < torch.accelerator.device_count(), (
                    f"DP adjusted local rank {self.local_rank} is out of "
                    f"bounds for {torch.accelerator.device_count()} devices."
                )

            visible_device_index = (
                current_platform.logical_device_id_to_visible_device_id(self.local_rank)
            )
            self.device = torch.device(
                f"{current_platform.device_type}:{visible_device_index}"
            )
            current_platform.set_device(self.device)

            current_platform.check_if_supports_dtype(self.model_config.dtype)

            # Initialize the distributed environment BEFORE taking
            # memory snapshot
            # This ensures NCCL buffers are allocated before we measure
            # available memory
            init_worker_distributed_environment(
                self.vllm_config,
                self.rank,
                self.distributed_init_method,
                self.local_rank,
                current_platform.dist_backend,
            )

            if self.use_v2_model_runner:
                logger.info_once("Using V2 Model Runner")

            if current_platform.device_type == "npu":
                from vllm_fl.dispatch.backends.vendor.ascend.impl.triton_utils import (
                    init_device_properties_triton,
                )

                init_device_properties_triton()

            # Set random seed.
            set_random_seed(self.model_config.seed)

            # Now take memory snapshot after NCCL is initialized
            gc.collect()
            torch.accelerator.empty_cache()

            # take current memory snapshot
            self.init_snapshot = init_snapshot = MemorySnapshot(device=self.device)
            self.requested_memory = request_memory(init_snapshot, self.cache_config)
            logger.debug("worker init memory snapshot: %r", self.init_snapshot)
            logger.debug(
                "worker requested memory: %sGiB", format_gib(self.requested_memory)
            )
        else:
            raise RuntimeError(f"Unsupported device type: {self.device_config.device}")

        # DSpark target and draft CUDA graphs retain workspace views concurrently.
        num_ubatches = 2 if self.vllm_config.parallel_config.enable_dbo else 1
        init_workspace_manager(
            self.device,
            num_ubatches,
            _num_workspace_lanes(self.vllm_config, self.use_v2_model_runner),
        )

        # Construct the model runner
        if self.use_v2_model_runner:
            vendor = getattr(current_platform, "vendor_name", None)
            if current_platform.device_type == "npu":
                from vllm_fl.dispatch.backends.vendor.ascend.patches import (
                    ascend_v2_device,
                )

                ascend_v2_device.install_ascend_v2_device_shims()
                from vllm_fl.dispatch.backends.vendor.ascend.worker.model_runner_v2 import (
                    GPUModelRunnerFLV2 as GPUModelRunnerV2,
                )
            else:
                if vendor == "metax":
                    from vllm_fl.worker.metax_v2 import prepare_metax_v2_runtime

                    prepare_metax_v2_runtime(self.vllm_config)
                elif vendor == "amd":
                    from vllm_fl.dispatch.backends.vendor.amd.v2_runner_compat import (
                        install_v2_runner_compat,
                    )

                    install_v2_runner_compat()
                elif getattr(current_platform, "device_type", "") == "txda":
                    # TXDA adaptations for the upstream V2 runner; see
                    # vllm_fl/dispatch/backends/vendor/txda/patches/.
                    from vllm_fl.dispatch.backends.vendor.txda.patches import (
                        v2_runner_compat as txda_v2_runner_compat,
                    )

                    txda_v2_runner_compat.install_v2_runner_compat()
                elif vendor == "thead":
                    # Platform-side adaptations for the upstream V2 runner; see
                    # vllm_fl/dispatch/backends/vendor/thead/patches/.
                    from vllm_fl.dispatch.backends.vendor.thead.patches import (
                        v2_runner_compat,
                    )

                    v2_runner_compat.install_v2_runner_compat()
                elif current_platform.device_type == "musa":
                    _install_v2_runner_compat()
                from vllm.v1.worker.gpu.model_runner import (
                    GPUModelRunner as GPUModelRunnerV2,
                )

            if getattr(current_platform, "vendor_name", None) == "iluvatar":
                from vllm_fl.dispatch.backends.vendor.iluvatar.worker.model_runner_v2 import (
                    IluvatarGPUModelRunnerV2 as GPUModelRunnerV2,
                )

            # HACK(woosuk): This is a temporary fix to avoid type errors.
            self.model_runner: GPUModelRunner = GPUModelRunnerV2(  # type: ignore
                self.vllm_config, self.device
            )
            if vendor == "metax":
                init_logger("vllm.metax_v2").info_once(
                    "MetaX V2 model runner: %s.%s",
                    type(self.model_runner).__module__,
                    type(self.model_runner).__qualname__,
                )
        else:
            from vllm_fl.worker.model_runner import ModelRunnerFL

            self.model_runner = ModelRunnerFL(self.vllm_config, self.device)

        if self.rank == 0:
            # If usage stat is enabled, collect relevant info.
            report_usage_stats(self.vllm_config)

    def handle_ft_command(self, ft_request):
        assert self.worker_sentinel is not None
        return self.worker_sentinel.handle_command(ft_request)

    # FIXME(youkaichao & ywang96): Use TorchDispatchMode instead of memory pool
    # to hijack tensor allocation.
    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        with (
            self._maybe_get_memory_pool_context(tag="weights"),
            set_current_vllm_config(self.vllm_config),
            # 20 MiB is the minimum PyTorch allows for max_split_size_mb.
            self._scoped_allocator_max_split(max_split_size_mb=20),
        ):
            self.model_runner.load_model(load_dummy_weights=load_dummy_weights)

        # The checkpoint reader uses CPU tensors. Only the opt-in embedding
        # worker delays ATen dispatch until loading succeeds, before profiling.
        if getattr(self, "_defer_embedding_aten", False):
            from vllm_fl.worker.runtime import _enable_flaggems_aten

            _enable_flaggems_aten(self.rank)
            self._defer_embedding_aten = False

        if (
            self.use_v2_model_runner
            and getattr(current_platform, "vendor_name", None) == "metax"
            and self.vllm_config.compilation_config.mode != CompilationMode.NONE
        ):
            # ModelRunnerFL normally resolves CachedOps before Dynamo tracing.
            # Upstream V2 does not know FL's lazy dispatch registry.
            from vllm_fl.dispatch import warmup_cached_ops

            warmup_cached_ops()
        if self.vllm_config.weight_transfer_config is not None:
            self.weight_transfer_engine = WeightTransferEngineFactory.create_engine(
                self.vllm_config.weight_transfer_config,
                self.vllm_config,
                self.device,
                self.model_runner.get_model(),
            )

        if (
            self.device.type == "npu"
            or getattr(current_platform, "vendor_name", "") == "metax"
        ):
            # Keep the Dynamo thread guard stable from graph warmup to serving.
            set_torch_threads_for_runtime()

    def update_config(self, overrides: dict[str, Any]) -> None:
        self.model_runner.update_config(overrides)

    def reload_weights(self, *args, **kwargs) -> None:
        with set_current_vllm_config(self.vllm_config):
            self.model_runner.reload_weights(*args, **kwargs)

    @managed_inference_mode()
    def determine_available_memory(self) -> int:
        """Profiles the peak memory usage of the model to determine how much
        memory can be used for KV cache without OOMs.

        The engine will first conduct a profiling of the existing memory usage.
        Then, it calculates the free memory that can be used for KV cache in
        bytes.

        Tip:
            You may limit the usage of GPU memory
            by adjusting the `gpu_memory_utilization` parameter.
        """
        if current_platform.device_type == "txda":
            # TXDA cannot profile the peak allocation safely. Honor the vLLM
            # byte budget first, retaining the legacy override/default when
            # no explicit budget was supplied.
            kv_cache_memory_bytes = self.cache_config.kv_cache_memory_bytes
            if kv_cache_memory_bytes is None:
                try:
                    kv_cache_memory_bytes = int(
                        os.environ.get("VLLM_TXDA_KV_CACHE_SIZE", 20 * GiB_bytes)
                    )
                except ValueError as exc:
                    raise ValueError(
                        "VLLM_TXDA_KV_CACHE_SIZE must be a positive integer in bytes."
                    ) from exc
            if kv_cache_memory_bytes <= 0:
                raise ValueError(
                    "TXDA KV cache memory must be positive; check "
                    "kv_cache_memory_bytes or VLLM_TXDA_KV_CACHE_SIZE."
                )
            logger.info(
                "TXDA: skipping memory profiling; using %.2f GiB for KV cache.",
                kv_cache_memory_bytes / GiB_bytes,
            )
            return kv_cache_memory_bytes

        maybe_apply_startup_plan(self)

        is_amd = getattr(current_platform, "vendor_name", None) == "amd"
        if is_amd:
            # The upstream V2 runner can compile during either profile_run.
            from vllm_fl.dispatch import warmup_cached_ops

            warmup_cached_ops(amd_compile=True)

        # The first compile uses the active config to select the graph wrapper
        # whose registry the upstream V2 graph profiler manages.
        profile_config = (
            set_current_vllm_config(self.vllm_config)
            if is_amd and self.use_v2_model_runner
            else nullcontext()
        )
        if kv_cache_memory_bytes := self.cache_config.kv_cache_memory_bytes:
            # still need a profile run which compiles the model for
            # max_num_batched_tokens
            with profile_config:
                self.model_runner.profile_run()

            msg = (
                f"Initial free memory {format_gib(self.init_snapshot.free_memory)} "
                f"GiB, reserved {format_gib(kv_cache_memory_bytes)} GiB memory for "
                "KV Cache as specified by kv_cache_memory_bytes config and "
                "skipped memory profiling. This does not respect the "
                "gpu_memory_utilization config. Only use kv_cache_memory_bytes "
                "config when you want manual control of KV cache memory "
                "size. If OOM'ed, check the difference of initial free "
                "memory between the current run and the previous run "
                "where kv_cache_memory_bytes is suggested and update it "
                "correspondingly."
            )
            logger.info(msg)
            return reserve_mm_ipc_gpu_memory(
                kv_cache_memory_bytes,
                self.model_config.multimodal_config,
                getattr(self.parallel_config, "_api_process_count", 1),
            )

        # Execute a forward pass with dummy inputs to profile the memory usage
        # of the model.
        with (
            memory_profiling(
                self.init_snapshot,
                weights_memory=int(self.model_runner.model_memory_usage),
            ) as profile_result,
            profile_config,
        ):
            self.model_runner.profile_run()

        # Profile CUDA graph memory if graphs will be captured.
        # ROCm is included: #44825 moved the profiler to
        # torch.accelerator.get_memory_info (reliable on ROCm, as used by
        # the AMD-CI mem tests), and graph_pool_handle resolves to the same
        # torch.cuda handle the live capture path already uses on ROCm.
        # XPU stays excluded (see #39977).
        cudagraph_memory_estimate = 0
        # ``is_cuda_alike`` already covers CUDA and ROCm; keeps MUSA, Metax and
        # the other graph-capable vendors that relied on it. TXDA and Kunlunxin
        # run graphs off the accelerator stream but still need the budget, so
        # they are added to the original condition rather than replacing it.
        # T-Head V2 can fault in the profiling capture or the subsequent real
        # capture. Leave graph capture to compile_or_warm_up_model on this path.
        if (
            (
                current_platform.is_cuda_alike()
                or getattr(current_platform, "vendor_name", None) == "kunlunxin"
                or current_platform.device_type == "txda"
            )
            and self.vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
            and not (
                getattr(current_platform, "vendor_name", None) == "thead"
                and self.use_v2_model_runner
            )
        ):
            cudagraph_memory_estimate = self.model_runner.profile_cudagraph_memory()

        # Platforms that the upstream estimator cannot cover reserve their own
        # headroom; everything else keeps the original budget.
        vendor_cudagraph_headroom = 0
        if getattr(current_platform, "vendor_name", "") == "hygon":
            from vllm_fl.dispatch.backends.vendor.hygon.worker import (
                cudagraph_memory_headroom,
            )

            vendor_cudagraph_headroom = cudagraph_memory_headroom(self.vllm_config)

        # Respect the opt-in flag as originally designed.
        cudagraph_memory_estimate_applied = (
            cudagraph_memory_estimate
            if envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS
            else 0
        ) + vendor_cudagraph_headroom

        self.total_consumed = profile_result.total_consumed
        self.peak_activation_memory = (
            profile_result.transient_peak_headroom + cudagraph_memory_estimate_applied
        )
        self.cudagraph_memory_estimate = cudagraph_memory_estimate

        free_gpu_memory = profile_result.after_profile.free_memory
        # NOTE(woosuk): Here we assume that the other processes using the same
        # GPU did not change their memory usage during the profiling.
        assert self.init_snapshot.free_memory >= free_gpu_memory, (
            "Error in memory profiling. "
            f"Initial free memory {format_gib(self.init_snapshot.free_memory)} GiB, "
            f"current free memory {format_gib(free_gpu_memory)} GiB. "
            "This happens when other processes sharing the same container "
            "release GPU memory while vLLM is profiling during initialization. "
            "To fix this, ensure consistent GPU memory allocation or "
            "isolate vLLM in its own container."
        )
        self.available_kv_cache_memory_bytes = (
            self.requested_memory
            - profile_result.non_kv_cache_memory
            - cudagraph_memory_estimate_applied
        )

        if current_platform.device_type == "musa":
            native_free_after_graph_profile = int(
                current_platform.torch_device_fn.mem_get_info(self.device)[0]
            )
            init_logger("vllm.musa_graph_profile").info(
                "MUSA KV budget before MM IPC reserve on %s (bytes): "
                "requested=%d, non_kv=%d, total_consumed=%d, transient_peak=%d, "
                "graph_estimate=%d, graph_applied=%d, available_kv=%d, "
                "initial_free=%d, profile_free=%d, native_free_after_graph_profile=%d, "
                "total=%d",
                self.device,
                self.requested_memory,
                profile_result.non_kv_cache_memory,
                profile_result.total_consumed,
                profile_result.transient_peak_headroom,
                cudagraph_memory_estimate,
                cudagraph_memory_estimate_applied,
                self.available_kv_cache_memory_bytes,
                self.init_snapshot.free_memory,
                free_gpu_memory,
                native_free_after_graph_profile,
                self.init_snapshot.total_memory,
            )

        if (
            current_platform.device_type == "musa"
            and self.available_kv_cache_memory_bytes <= 0
        ):
            logger.error(
                "MUSA KV cache memory budget exhausted on %s (bytes): "
                "requested=%d, non_kv=%d, total_consumed=%d, transient_peak=%d, "
                "graph_estimate=%d, graph_applied=%d, available_kv=%d, "
                "initial_free=%d, profile_free=%d, total=%d",
                self.device,
                self.requested_memory,
                profile_result.non_kv_cache_memory,
                profile_result.total_consumed,
                profile_result.transient_peak_headroom,
                cudagraph_memory_estimate,
                cudagraph_memory_estimate_applied,
                self.available_kv_cache_memory_bytes,
                self.init_snapshot.free_memory,
                free_gpu_memory,
                self.init_snapshot.total_memory,
            )

        unrequested_memory = self.init_snapshot.free_memory - self.requested_memory
        logger.debug(
            "Initial free memory: %s GiB; Requested memory: %f (util), %s GiB",
            format_gib(self.init_snapshot.free_memory),
            self.cache_config.gpu_memory_utilization,
            format_gib(self.requested_memory),
        )
        logger.debug(
            "Free memory after profiling: %s GiB (total), %s GiB (within requested)",
            format_gib(free_gpu_memory),
            format_gib(free_gpu_memory - unrequested_memory),
        )
        logger.debug(profile_result)
        logger.info_once(
            "Available KV cache memory: %s GiB",
            format_gib(self.available_kv_cache_memory_bytes),
        )

        if cudagraph_memory_estimate > 0:
            total_mem = self.init_snapshot.total_memory
            current_util = self.cache_config.gpu_memory_utilization
            cg_util_delta = cudagraph_memory_estimate / total_mem
            if envs.VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS:
                equiv_util = round(current_util - cg_util_delta, 4)
                suggested_util = min(
                    round(current_util + cg_util_delta, 4),
                    1.0,
                )
                logger.info(
                    "CUDA graph memory profiling is enabled (default since "
                    "v0.21.0). The current --gpu-memory-utilization=%.4f is "
                    "equivalent to --gpu-memory-utilization=%.4f without "
                    "CUDA graph memory profiling. To maintain the same "
                    "effective KV cache size as before, increase "
                    "--gpu-memory-utilization to %.4f. To disable, set "
                    "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0.",
                    current_util,
                    equiv_util,
                    suggested_util,
                )
            else:
                suggested_util = min(
                    round(current_util + cg_util_delta, 4),
                    1.0,
                )
                logger.warning(
                    "CUDA graph memory profiling is disabled "
                    "(VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0). "
                    "Without it, CUDA graph memory is not accounted for "
                    "during KV cache allocation, which may require lowering "
                    "--gpu-memory-utilization to avoid OOM. Consider "
                    "re-enabling it (the default as of v0.21.0) and increasing "
                    "--gpu-memory-utilization from %.4f to %.4f.",
                    current_util,
                    suggested_util,
                )

        return reserve_mm_ipc_gpu_memory(
            int(self.available_kv_cache_memory_bytes),
            self.model_config.multimodal_config,
            getattr(self.parallel_config, "_api_process_count", 1),
        )

    def get_kv_connector_handshake_metadata(
        self,
    ) -> dict[tuple[int, int], KVConnectorHandshakeMetadata] | None:
        """Get KV connector metadata from this worker if available.

        Returned dict is keyed by `(pp_rank, tp_rank)`.
        """

        if not has_kv_transfer_group():
            return None

        connector = get_kv_transfer_group()
        # Return None for connectors that don't need to exchange handshake
        # metadata across workers.
        if (metadata := connector.get_handshake_metadata()) is None:
            return None

        pp_rank = get_pp_group().rank_in_group
        tp_rank = get_tp_group().rank_in_group
        return {(pp_rank, tp_rank): metadata}

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        # The upstream V2 path calls this outside any config context, but the
        # TXDA attention backend resolves its supported kernel block sizes
        # through get_current_vllm_config(). Enter the context there so the V2
        # runner sees the configuration this worker was built with; every
        # other backend keeps the upstream call unchanged.
        if current_platform.device_type != "txda":
            return self.model_runner.get_kv_cache_spec()
        with set_current_vllm_config(self.vllm_config):
            return self.model_runner.get_kv_cache_spec()

    def get_supported_kv_cache_layouts(self) -> list[str]:
        # This RPC is outside WorkerWrapperBase's init/load contexts. Ascend
        # selects planar or dense hybrid layouts from the current model config.
        with set_current_vllm_config(self.vllm_config):
            return super().get_supported_kv_cache_layouts()

    def update_max_model_len(self, max_model_len: int) -> None:
        """Update max_model_len after auto-fit to GPU memory.
        This is called when max_model_len=-1 is used and the engine
        automatically determines the maximum context length that fits
        in GPU memory. Workers need to update their cached max_model_len
        to match the engine's decision.
        """
        self.model_config.max_model_len = max_model_len
        if self.model_runner is not None:
            self.model_runner.update_max_model_len(max_model_len)
        logger.debug("Updated max_model_len to %d", max_model_len)

    @instrument(span_name="Allocate KV cache")
    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        """Allocate GPU KV cache with the specified kv_cache_config."""

        # Update local config with adjusted num blocks after profiling,
        # so that it's available to the warmup stage.
        self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks

        # Init kv cache connector here, because it requires
        # `kv_cache_config`.
        # NOTE(Kuntai): This need to be done before `initialize_kv_cache`,
        # because `initialize_kv_cache` will inject kv cache groups not
        # related to kv cache connector (e.g. kv cache sharing layers).
        ensure_kv_transfer_initialized(self.vllm_config, kv_cache_config)

        with self._maybe_get_memory_pool_context(tag="kv_cache"):
            self.model_runner.initialize_kv_cache(kv_cache_config)

        # vLLM 0.32 moved the flag to ``VllmConfig.aux_output_config``; the
        # ModelConfig field only exists on older builds. Only ``ModelRunnerFL``
        # has the capturer hook: the V2 runner owns routed-expert output through
        # the AuxOutput connector it creates inside ``initialize_kv_cache`` and
        # exposes no ``init_routed_experts_capturer``.
        if not self.use_v2_model_runner:
            aux_output_config = getattr(self.vllm_config, "aux_output_config", None)
            routed_experts_source = (
                aux_output_config
                if aux_output_config is not None
                else self.model_config
            )
            if getattr(routed_experts_source, "enable_return_routed_experts", False):
                self.model_runner.init_routed_experts_capturer()

        # Build KV-zero metadata outside the CuMem pool so the bookkeeping
        # GPU tensors (seg_addrs, block-id buffers) use the standard PyTorch
        # allocator and are not discarded during sleep/wake cycles.
        if getattr(kv_cache_config, "needs_kv_cache_zeroing", False) and hasattr(
            self.model_runner, "_init_kv_zero_meta"
        ):
            self.model_runner._init_kv_zero_meta()

    @instrument(span_name="Warmup (GPU)")
    def compile_or_warm_up_model(self) -> CompilationTimes:
        warmup_sizes: list[int] = []

        if self.vllm_config.compilation_config.mode == CompilationMode.VLLM_COMPILE:
            # warm up sizes that are not in cudagraph capture sizes,
            # but users still want to compile for better performance,
            # e.g. for the max-num-batched token size in chunked prefill.
            compile_sizes = self.vllm_config.compilation_config.compile_sizes
            warmup_sizes = compile_sizes.copy() if compile_sizes is not None else []  # type: ignore[assignment]
            cg_capture_sizes: list[int] = []

            if self.vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE:
                cg_sizes = self.vllm_config.compilation_config.cudagraph_capture_sizes
                cg_capture_sizes = [] if cg_sizes is None else cg_sizes
                warmup_sizes = [x for x in warmup_sizes if x not in cg_capture_sizes]

            compile_ranges = self.vllm_config.compilation_config.get_compile_ranges()
            # For each compile_range, if none of the batch sizes
            # in warmup_sizes or cudagraph_capture_sizes are in the range,
            # add the end of the range to ensure compilation/warmup.
            all_sizes = set(cg_capture_sizes)
            all_sizes.update([x for x in warmup_sizes if isinstance(x, int)])
            for compile_range in compile_ranges:
                if not any(x in compile_range for x in all_sizes):
                    warmup_sizes.append(compile_range.end)

        # We skip EPLB here since we don't want to record dummy metrics
        for size in sorted(warmup_sizes, reverse=True):
            logger.info("Compile and warming up model for size %d", size)
            self.model_runner._dummy_run(size, skip_eplb=True, remove_lora=False)
        self.model_runner.maybe_remove_all_loras(self.model_runner.lora_config)

        # Warmup and tune the kernels used during model execution before
        # cuda graph capture.
        if (
            current_platform.device_type == "txda"
            or getattr(current_platform, "vendor_name", None) == "kunlunxin"
        ):
            logger.warning(
                "Detected %s device, skipping generic kernel_warmup",
                getattr(
                    current_platform,
                    "vendor_name",
                    current_platform.device_type,
                ),
            )
        else:
            try:
                kernel_warmup(self)
            except ImportError as e:
                # vllm 0.24.0's kernel_warmup unconditionally imports
                # minimax_m3_msa_warmup, whose chain reaches torchvision.
                # torchvision is not installed on OOT runtimes (installing it
                # would overwrite the vendor-matched torch matrix); the warmup
                # is a no-op for any model other than MiniMaxM3, so skip it.
                logger.warning("kernel_warmup skipped: %s", e)

        cuda_graph_memory_bytes = 0
        if not self.model_config.enforce_eager:
            cuda_graph_memory_bytes = self.model_runner.capture_model()

        # Compare actual vs estimated CUDA graph memory (if we did profiling)
        if (
            hasattr(self, "cudagraph_memory_estimate")
            and self.cudagraph_memory_estimate > 0
        ):
            GiB = lambda b: round(b / GiB_bytes, 2)
            diff = abs(cuda_graph_memory_bytes - self.cudagraph_memory_estimate)
            logger.info(
                "CUDA graph pool memory: %s GiB (actual), %s GiB (estimated), "
                "difference: %s GiB (%.1f%%).",
                GiB(cuda_graph_memory_bytes),
                GiB(self.cudagraph_memory_estimate),
                GiB(diff),
                100 * diff / max(cuda_graph_memory_bytes, 1),
            )

        if self.cache_config.kv_cache_memory_bytes is None and hasattr(
            self, "peak_activation_memory"
        ):
            # Suggests optimal kv cache memory size if we rely on
            # memory_profiling to guess the kv cache memory size which
            # provides peak_activation_memory and a few other memory
            # consumption. `memory_profiling` does not consider
            # CUDAGraph memory size and may not utilize all gpu memory.
            # Users may want fine-grained control to specify kv cache
            # memory size.

            # empirically observed that the memory profiling may
            # slightly underestimate the memory consumption.
            # So leave a small buffer (=150MiB) to avoid OOM.
            redundancy_buffer_memory = 150 * (1 << 20)

            non_kv_cache_memory = (
                self.total_consumed
                + self.peak_activation_memory
                + cuda_graph_memory_bytes
            )
            kv_cache_memory_bytes_to_gpu_limit = (
                self.init_snapshot.free_memory
                - non_kv_cache_memory
                - redundancy_buffer_memory
            )
            kv_cache_memory_bytes_to_requested_limit = (
                int(self.requested_memory)
                - non_kv_cache_memory
                - redundancy_buffer_memory
            )

            msg = (
                f"Free memory on device "
                f"({format_gib(self.init_snapshot.free_memory)}/"
                f"{format_gib(self.init_snapshot.total_memory)} GiB) on startup. "
                f"Desired GPU memory utilization is "
                f"({self.cache_config.gpu_memory_utilization}, "
                f"{format_gib(self.requested_memory)} GiB). "
                f"Actual usage is {format_gib(self.total_consumed)} "
                f"GiB for consumed memory (weights + non-torch), "
                f"{format_gib(self.peak_activation_memory)} GiB "
                f"for peak activation, and {format_gib(cuda_graph_memory_bytes)} "
                f"GiB for CUDAGraph memory. Replace gpu_memory_utilization "
                f"config with `--kv-cache-memory="
                f"{kv_cache_memory_bytes_to_requested_limit}` "
                f"({format_gib(kv_cache_memory_bytes_to_requested_limit)} GiB) to fit "
                f"into requested memory, or `--kv-cache-memory="
                f"{kv_cache_memory_bytes_to_gpu_limit}` "
                f"({format_gib(kv_cache_memory_bytes_to_gpu_limit)} GiB) to fully "
                f"utilize gpu memory. Current kv cache memory in use is "
                f"{format_gib(self.available_kv_cache_memory_bytes)} GiB."
            )

            logger.info(msg)

            maybe_save_startup_plan(self, kv_cache_memory_bytes_to_requested_limit)

        if self.use_v2_model_runner:
            if self.vllm_config.kernel_config.enable_jit_warmup:
                # V2: Run full execute_model + sample_tokens to JIT compile
                # triton kernels. Gated the way upstream gates it: enforce_eager
                # (and -cc.mode=none) clear this flag because runtime JIT is
                # then expected, and a vendor compiler that cannot lower one of
                # vllm's own warmup kernels would otherwise fail startup.
                warmup_kernels(
                    self.model_runner, self.execute_model, self.sample_tokens
                )
        elif get_pp_group().is_last_rank:
            # V1: Warm up sampler and preallocate memory buffer for logits and other
            # sampling related tensors of max possible shape to avoid memory
            # fragmentation issue.
            # NOTE: This is called after `capture_model` on purpose to prevent
            # memory buffers from being cleared by `torch.accelerator.empty_cache`.
            max_num_reqs = min(
                self.scheduler_config.max_num_seqs,
                self.scheduler_config.max_num_batched_tokens,
            )

            # We skip EPLB here since we don't want to record dummy metrics
            hidden_states, last_hidden_states = self.model_runner._dummy_run(
                num_tokens=max_num_reqs,
                skip_eplb=True,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
            )
            if self.model_runner.is_pooling_model:
                self.model_runner._dummy_pooler_run(hidden_states)
            else:
                self.model_runner._dummy_sampler_run(hidden_states=last_hidden_states)

        # Reset the seed to ensure that the random state is not affected by
        # the model initialization and profiling.
        set_random_seed(self.model_config.seed)

        # Eagerly trigger inductor's once-per-process lazy inits during
        # warmup (rather than on a later compile cache-miss at runtime).
        c_config = self.compilation_config
        if c_config.mode != CompilationMode.NONE and c_config.backend == "inductor":
            from vllm.compilation.compiler_interface import (
                trigger_inductor_lazy_init,
            )

            trigger_inductor_lazy_init(self.device)

        # All warmup is done — start monitoring for unexpected JIT
        # compilations that would cause latency spikes during inference.
        from vllm.utils.jit_monitor import activate as activate_jit_monitor

        # Ascend, MetaX and Kunlunxin permit runtime JIT without kernel warmup.
        is_ascend_or_metax = (
            self.device.type == "npu"
            or getattr(current_platform, "vendor_name", None) == "metax"
        )
        jit_monitor_requires_warmup = (
            is_ascend_or_metax
            or getattr(current_platform, "vendor_name", None) == "kunlunxin"
        )
        if (
            not jit_monitor_requires_warmup
            or self.vllm_config.kernel_config.enable_jit_warmup
        ):
            activate_jit_monitor(
                mode=self.observability_config.jit_monitor_mode,
                verbose=self.observability_config.jit_monitor_verbose,
            )

        # Freeze the worker heap so the GC won't scan static objects
        # (model weights, KV caches, CUDA graphs) during inference.
        freeze_gc_heap()
        maybe_attach_gc_debug_callback()

        # Warmup / first-compile is done — activate the `VLLM_GPU_SYNC_CHECK`
        # gate so subsequent `execute_model` / `sample_tokens` calls enforce it.
        enable_gpu_sync_check()

        if not is_ascend_or_metax:
            set_torch_threads_for_runtime()

        return CompilationTimes(
            language_model=self.compilation_config.compilation_time,
            encoder=self.compilation_config.encoder_compilation_time,
        )

    def reset_mm_cache(self) -> None:
        self.model_runner.reset_mm_cache()

    def reset_encoder_cache(self) -> None:
        self.model_runner.reset_encoder_cache()

    def get_model(self) -> nn.Module:
        return self.model_runner.get_model()

    def get_draft_model(self) -> nn.Module | None:
        return self.model_runner.get_draft_model()

    def supports_draft_weight_updates(self) -> bool:
        engine = self.weight_transfer_engine
        speculative_config = self.speculative_config
        get_draft_model = getattr(self.model_runner, "get_draft_model", None)
        return (
            engine is not None
            and engine.supports_draft_weight_update
            and callable(get_draft_model)
            and get_draft_model() is not None
            and speculative_config is not None
            and speculative_config.draft_model_config is not None
        )

    def _set_draft_weight_update_target(self) -> None:
        assert self.weight_transfer_engine is not None

        draft_model = self.get_draft_model()
        if draft_model is None:
            raise RuntimeError(
                "Draft model weight update requested, but no draft model is configured."
            )

        speculative_config = self.speculative_config
        if speculative_config is None or speculative_config.draft_model_config is None:
            raise RuntimeError(
                "Draft model weight update requested, but no draft model "
                "config is configured."
            )

        self.weight_transfer_engine.set_weight_update_target(
            draft_model, speculative_config.draft_model_config
        )

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        return self.model_runner.get_supported_tasks()

    def get_compilation_match_table(self) -> dict[str, int]:
        from vllm.compilation.passes.vllm_inductor_pass import get_match_table

        return get_match_table()

    def get_encoder_timing_stats(self) -> dict[str, dict[str, float | int]]:
        """Get encoder timing stats from model runner."""
        return self.model_runner.get_encoder_timing_stats()

    def annotate_profile(self, scheduler_output):
        # add trace annotation so that we can easily distinguish
        # context/generation request numbers in each iteration.
        # A context request is a request that has not yet generated any tokens
        if not self.profiler:
            return nullcontext()

        self.profiler.step()
        if not self.profiler.is_running:
            return nullcontext()

        iteration_details = compute_iteration_details(scheduler_output)

        if self.vllm_config.profiler_config.detailed_trace_annotation:
            # Compute roofline-model metrics per request, split by phase
            # (context vs generation). These help estimate compute and
            # memory intensity from the trace.
            #
            # Per-request quantities:
            #   query_len = number of scheduled (new) tokens for this request
            #   seq_len   = total sequence length (computed + scheduled tokens)
            #
            # Aggregated across requests in each phase
            # (ctx_=context, gen_=generation):
            #   seq_len_sum = sum of seq_len   (total KV length)
            #   qq_compute  = sum of query_len*query_len
            #                 (proxy for QK^T compute cost)
            #   qk_compute  = sum of query_len*seq_len
            #                 (proxy for QK^T compute cost for decode and
            #                  chunked prefill)
            #   total_scheduled_tokens = scheduled tokens across all requests
            ctx_seq_len_sum = 0
            ctx_qq_compute = 0
            ctx_qk_compute = 0
            gen_seq_len_sum = 0
            gen_qq_compute = 0
            gen_qk_compute = 0
            total_scheduled_tokens = 0

            # Build a map of req_id -> num_computed_tokens for all requests
            new_req_ids = {
                new_req.req_id for new_req in scheduler_output.scheduled_new_reqs
            }
            num_computed_tokens_ids = {
                new_req.req_id: new_req.num_computed_tokens
                for new_req in scheduler_output.scheduled_new_reqs
            }
            for req_id, num_computed_tokens in zip(
                scheduler_output.scheduled_cached_reqs.req_ids,
                scheduler_output.scheduled_cached_reqs.num_computed_tokens,
            ):
                num_computed_tokens_ids[req_id] = num_computed_tokens

            # Accumulate per-phase metrics
            for req_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
                query_len = num_tokens
                total_scheduled_tokens += query_len
                seq_len = num_computed_tokens_ids.get(req_id, 0) + query_len
                if (
                    scheduler_output.scheduled_cached_reqs.is_context_phase(req_id)
                    or req_id in new_req_ids
                ):
                    ctx_seq_len_sum += seq_len
                    ctx_qq_compute += query_len * query_len
                    ctx_qk_compute += query_len * seq_len
                else:
                    gen_seq_len_sum += seq_len
                    gen_qq_compute += query_len * query_len
                    gen_qk_compute += query_len * seq_len
            annotation = "".join(
                [
                    "execute_",
                    str(total_scheduled_tokens),
                    "_context_",
                    str(iteration_details.num_ctx_requests),
                    "(sq",
                    str(iteration_details.num_ctx_tokens),
                    "sk",
                    str(ctx_seq_len_sum),
                    "sqsq",
                    str(ctx_qq_compute),
                    "sqsk",
                    str(ctx_qk_compute),
                    ")_generation_",
                    str(iteration_details.num_generation_requests),
                    "(sq",
                    str(iteration_details.num_generation_tokens),
                    "sk",
                    str(gen_seq_len_sum),
                    "sqsq",
                    str(gen_qq_compute),
                    "sqsk",
                    str(gen_qk_compute),
                    ")",
                ]
            )
        else:
            annotation = "".join(
                [
                    "execute_context_",
                    str(iteration_details.num_ctx_requests),
                    "(",
                    str(iteration_details.num_ctx_tokens),
                    ")",
                    "_generation_",
                    str(iteration_details.num_generation_requests),
                    "(",
                    str(iteration_details.num_generation_tokens),
                    ")",
                ]
            )
        return self.profiler.annotate_context_manager(annotation)

    @managed_inference_mode()
    @with_gpu_sync_check
    def sample_tokens(
        self, grammar_output: "GrammarOutput | None"
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        return self.model_runner.sample_tokens(grammar_output)

    @managed_inference_mode()
    @with_gpu_sync_check
    def execute_model(
        self, scheduler_output: "SchedulerOutput"
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        # ensure any previous non-blocking PP sends are complete
        if self._pp_send_work:
            for handle in self._pp_send_work:
                handle.wait()
            self._pp_send_work = []

        intermediate_tensors = None
        forward_pass = scheduler_output.total_num_scheduled_tokens > 0
        all_gather_tensors = {}

        if forward_pass and not get_pp_group().is_first_rank:
            tensor_dict, comm_handles, comm_postprocess = (
                get_pp_group().irecv_tensor_dict(
                    all_gather_group=get_tp_group(),
                    all_gather_tensors=all_gather_tensors,
                )
            )
            assert tensor_dict is not None
            intermediate_tensors = AsyncIntermediateTensors(
                tensor_dict,
                comm_handles=comm_handles,
                comm_postprocess=comm_postprocess,
            )

        with self.annotate_profile(scheduler_output):
            output = self.model_runner.execute_model(
                scheduler_output, intermediate_tensors
            )
            if (
                self.use_v2_model_runner
                and self.model_runner.is_pooling_model
                and output is None
            ):
                output = self.model_runner.pool()  # type: ignore
            if isinstance(
                output, ModelRunnerOutput | AsyncModelRunnerOutput | NoneType
            ):
                return output

        assert isinstance(output, IntermediateTensors)
        parallel_config = self.vllm_config.parallel_config
        assert (
            parallel_config.distributed_executor_backend != "external_launcher"
            and not get_pp_group().is_last_rank
        )

        # launch non-blocking send of intermediate tensors
        self._pp_send_work = get_pp_group().isend_tensor_dict(
            output.tensors,
            all_gather_group=get_tp_group(),
            all_gather_tensors=all_gather_tensors,
        )

        if self.use_v2_model_runner and self.model_runner.is_pooling_model:
            self.model_runner.pool()

        return None

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self.model_runner.take_draft_token_ids()

    def profile(
        self,
        is_start: bool = True,
        profile_prefix: str | None = None,
        *,
        delay_iterations: int | None = None,
        max_iterations: int | None = None,
    ):
        # Check if profiling is enabled
        if self.profiler_config is None or self.profiler_config.profiler is None:
            raise RuntimeError(
                "Profiling is not enabled. Please set --profiler-config to enable "
                "profiling. Example: "
                "'--profiler-config.profiler=torch --profiler-config.torch_profiler_dir"
                "=YOUR_DIR_PATH_TO_DUMP_TRACE'"
            )

        if is_start:
            profiler_type = self.profiler_config.profiler
            # Generate the trace name by combining prefix with comprehensive rank suffix
            from vllm.distributed.utils import get_worker_rank_suffix

            rank_suffix = get_worker_rank_suffix(global_rank=self.rank)

            # Build the full trace name
            if profile_prefix:
                trace_name = f"{profile_prefix}_{rank_suffix}"
            else:
                trace_name = rank_suffix

            # Create the profiler wrapper only on the first start call
            if self.profiler is None:
                if profiler_type == "torch":
                    self.profiler = TorchProfilerWrapper(
                        self.profiler_config,
                        worker_name=trace_name,
                        local_rank=self.local_rank,
                        activities=["CPU", "CUDA"],
                    )
                    logger.debug(
                        "Starting torch profiler with trace name: %s", trace_name
                    )
                elif profiler_type == "cuda":
                    self.profiler = CudaProfilerWrapper(self.profiler_config)
                    logger.debug("Starting CUDA profiler")
                elif profiler_type == "proton":
                    self.profiler = ProtonProfilerWrapper(
                        self.profiler_config, worker_name=trace_name
                    )
                    logger.debug(
                        "Starting Proton profiler with trace name: %s", trace_name
                    )
                else:
                    # Config validation should prevent this code being reached
                    raise ValueError(
                        f"Invalid profiler value of {self.profiler_config.profiler}"
                    )

            # vLLM 0.32 passes these keywords even for an unbounded window.
            # Older wrappers only implement start() without overrides.
            if delay_iterations is None and max_iterations is None:
                self.profiler.start()
            else:
                self.profiler.start(
                    delay_iterations=delay_iterations,
                    max_iterations=max_iterations,
                )
            if self._slot_observer is not None:
                self._slot_observer.begin()
        else:
            if self.profiler is None:
                logger.warning("Profiler was not started, nothing to stop.")
                return
            try:
                self.profiler.stop()
                if self._slot_observer is not None:
                    self._slot_observer.end()
            finally:
                if self.profiler_config.profiler == "proton":
                    # Proton output names are fixed when the wrapper is constructed.
                    # Recreate it so the next profile_prefix is honored.
                    self.profiler = None

    def execute_dummy_batch(self) -> None:
        num_tokens = getattr(self.model_runner, "uniform_decode_query_len", 1)
        self.model_runner._dummy_run(num_tokens, uniform_decode=True)

    def add_lora(self, lora_request: LoRARequest) -> bool:
        return self.model_runner.add_lora(lora_request)

    def remove_lora(self, lora_id: int) -> bool:
        return self.model_runner.remove_lora(lora_id)

    def list_loras(self) -> set[int]:
        return self.model_runner.list_loras()

    def pin_lora(self, lora_id: int) -> bool:
        return self.model_runner.pin_lora(lora_id)

    def check_health(self) -> None:
        # worker will always be healthy as long as it's running.
        return

    def save_sharded_state(
        self,
        path: str,
        pattern: str | None = None,
        max_size: int | None = None,
    ) -> None:
        from vllm.model_executor.model_loader import ShardedStateLoader

        ShardedStateLoader.save_model(
            self.model_runner.model,
            path,
            pattern=pattern,
            max_size=max_size,
        )

    def save_tensorized_model(self, tensorizer_config: "TensorizerConfig") -> None:
        TensorizerLoader.save_model(
            self.get_model(),
            tensorizer_config=tensorizer_config,
            model_config=self.model_config,
        )

    def _check_weight_transfer_engine(self) -> None:
        if self.weight_transfer_engine is None:
            raise RuntimeError(
                "Weight transfer not configured. "
                "Please set weight_transfer_config to enable weight transfer."
            )

    def init_weight_transfer_engine(self, init_info: dict) -> None:
        """
        Initialize weight transfer mechanism.
        For NCCL backend, this creates a process group with the trainer.

        Args:
            init_info: Dictionary containing backend-specific initialization info
        """
        self._check_weight_transfer_engine()
        assert self.weight_transfer_engine is not None
        # Parse dict into backend-specific typed dataclass
        typed_init_info = self.weight_transfer_engine.parse_init_info(init_info)
        self.weight_transfer_engine.init_transfer_engine(typed_init_info)

    def start_weight_update(self) -> None:
        """
        Start a new weight update session.

        Delegates engine-specific preparation (e.g. layerwise reload setup) to
        the configured weight transfer engine. The worker only tracks that a
        session is active.
        """
        with set_current_vllm_config(self.vllm_config):
            self._start_weight_update()

    def start_draft_weight_update(self) -> None:
        """
        Like start_weight_update, but retargets the engine at the speculative
        draft model for this session.
        """
        with set_current_vllm_config(self.vllm_config):
            self._start_weight_update(is_draft=True)

    def _start_weight_update(self, is_draft: bool = False) -> None:
        self._check_weight_transfer_engine()
        assert self.weight_transfer_engine is not None

        if is_draft and not self.weight_transfer_engine.supports_draft_weight_update:
            raise RuntimeError(
                f"{type(self.weight_transfer_engine).__name__} does not support "
                "draft model weight updates."
            )

        if self._weight_update_active:
            raise RuntimeError(
                "start_weight_update called while a weight update is already "
                "active. Call finish_weight_update first."
            )

        try:
            if is_draft:
                self._set_draft_weight_update_target()
            self.weight_transfer_engine.start_weight_update()
        except BaseException:
            self.weight_transfer_engine.reset_weight_update_target()
            raise
        self._weight_update_active = True
        self._weight_update_is_draft = is_draft

    def update_weights(self, update_info: dict) -> None:
        """
        Receive one weight update chunk from the trainer.

        start_weight_update must be called before update_weights and
        finish_weight_update must be called after all chunks have been sent.
        Every chunk loads into whichever model the session's start_weight_update
        / start_draft_weight_update call selected.

        Args:
            update_info: Dictionary containing backend-specific update info
        """
        self._check_weight_transfer_engine()
        assert self.weight_transfer_engine is not None

        if not self._weight_update_active:
            raise RuntimeError(
                "start_weight_update must be called before update_weights."
            )

        with set_current_vllm_config(self.vllm_config):
            try:
                self.weight_transfer_engine.update_weights(update_info)
            except BaseException:
                self._weight_update_active = False
                self.weight_transfer_engine.reset_weight_update_target()
                raise

    def finish_weight_update(self) -> None:
        """Finish the current weight update session."""
        self._check_weight_transfer_engine()
        assert self.weight_transfer_engine is not None

        if not self._weight_update_active:
            raise RuntimeError(
                "finish_weight_update called without a matching start_weight_update."
            )

        with set_current_vllm_config(self.vllm_config):
            self.weight_transfer_engine.finish_weight_update()
            self.weight_transfer_engine.reset_weight_update_target()
            self._weight_update_active = False

        # Weight transfer bypasses GPUModelRunner.reload_weights().
        if not self._weight_update_is_draft:
            self.model_runner.reset_lora_state()

    def shutdown(self) -> None:
        gc.unfreeze()

        # has_kv_transfer_group can be None during interpreter shutdown.
        if ensure_kv_transfer_shutdown is not None:
            ensure_kv_transfer_shutdown()
        if ensure_ec_transfer_shutdown is not None:
            ensure_ec_transfer_shutdown()
        if self.profiler is not None:
            self.profiler.shutdown()

        if weight_transfer_engine := getattr(self, "weight_transfer_engine", None):
            weight_transfer_engine.shutdown()

        # Release GPU resources held by the model runner so that memory
        # can be reclaimed when running in-process
        if model_runner := getattr(self, "model_runner", None):
            model_runner.shutdown()

        # Release kept-alive cumem pools while the pluggable allocator wrappers
        # and callbacks are still alive, so MemPool teardown is not deferred to
        # interpreter finalization (pytorch/pytorch#145168).
        if current_platform.is_cuda_alike():
            from vllm.device_allocator.cumem import CuMemAllocator

            if CuMemAllocator.instance is not None:
                CuMemAllocator.instance.release_pools()

    def elastic_ep_execute(self, execute_method: str, *args, **kwargs):
        return self.elastic_ep_executor.execute(execute_method, *args, **kwargs)


def init_worker_distributed_environment(
    vllm_config: VllmConfig,
    rank: int,
    distributed_init_method: str | None = None,
    local_rank: int = -1,
    backend: str = "nccl",
) -> None:
    """Initialize the distributed environment."""
    parallel_config = vllm_config.parallel_config
    # vLLM 0.32 keeps the module under ``determinism``; the 0.28 location
    # (``layers.batch_invariant``) no longer exists.
    from vllm.model_executor.determinism.batch_invariant import (
        init_batch_invariance,
    )

    init_batch_invariance()
    override_envs_for_eplb(
        parallel_config,
        moe_backend=getattr(vllm_config.kernel_config, "moe_backend", None),
    )
    set_custom_all_reduce(not parallel_config.disable_custom_all_reduce)

    init_method = distributed_init_method or "env://"

    timeout = None
    if parallel_config.distributed_timeout_seconds is not None:
        timeout = timedelta(seconds=parallel_config.distributed_timeout_seconds)

    init_distributed_environment(
        parallel_config.world_size,
        rank,
        init_method,
        local_rank,
        _normalize_process_group_backend(backend),
        timeout,
    )

    ensure_model_parallel_initialized(
        parallel_config.tensor_parallel_size,
        parallel_config.pipeline_parallel_size,
        parallel_config.prefill_context_parallel_size,
        parallel_config.decode_context_parallel_size,
    )

    # Init ec connector here before KV caches init
    # NOTE: We do not init KV caches for Encoder-only instance in EPD disagg mode
    ensure_ec_transfer_initialized(vllm_config)
