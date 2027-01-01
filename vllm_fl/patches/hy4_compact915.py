# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 BAAI.
"""Install the opt-in HY4 V1 PP2 scheduler and feedback lifecycle."""

from functools import wraps

from vllm_fl.activation import PendingPatch, bind_patches
from vllm_fl.patches.hy4_compact915_feedback import feedback_patches, flush_feedback

_FINGERPRINT = "hy4-compact915-pp-v024"


def _engine_patches(config_cls, executor_cls, future_cls, scheduler_cls, enabled):
    queue_depth = config_cls.max_concurrent_batches
    initialize = executor_cls.__init__
    collective_rpc = executor_cls.collective_rpc
    shutdown = executor_cls.shutdown
    result = future_cls.result

    def patch(owner, attr, replacement, expected_params=()):
        return PendingPatch(
            target=f"{owner.__module__}.{owner.__qualname__}.{attr}",
            owner=owner,
            attr=attr,
            replacement=replacement,
            fingerprint=_FINGERPRINT,
            pristine=getattr(owner, attr),
            expected_params=expected_params,
            phase="engine",
        )

    @queue_depth.getter
    def compact915_queue_depth(self):
        if enabled(self):
            return self.parallel_config.pipeline_parallel_size + 1
        return queue_depth.fget(self)

    @wraps(initialize)
    def initialize_executor(self, vllm_config, *args, **kwargs):
        self._compact915_executor = enabled(vllm_config)
        if self._compact915_executor:
            scheduler_config = vllm_config.scheduler_config
            if scheduler_config.scheduler_cls not in (None, scheduler_cls):
                raise ValueError("HY4 compact915 cannot replace a custom scheduler")
            scheduler_config.scheduler_cls = scheduler_cls
        initialize(self, vllm_config, *args, **kwargs)

    def clear_latest(executor):
        future = getattr(executor, "_compact915_sample_future", None)
        if future is not None:
            future._compact915_executor_owner = None
            executor._compact915_sample_future = None

    def flush(executor):
        clear_latest(executor)
        # Native MP enqueues to both stages before waiting on any reply. The
        # receiver can post T while the sender is still in sample_tokens(T).
        collective_rpc(
            executor, flush_feedback, timeout=executor._compact915_feedback_timeout
        )

    @wraps(result)
    def wait_for_result(self, *args, **kwargs):
        executor = getattr(self, "_compact915_executor_owner", None)
        if executor is not None:
            flush(executor)
        return result(self, *args, **kwargs)

    @wraps(collective_rpc)
    def collective(
        self,
        method,
        timeout=None,
        args=(),
        kwargs=None,
        non_block=False,
        unique_reply_rank=None,
        kv_output_aggregator=None,
    ):
        enabled_for_executor = getattr(self, "_compact915_executor", False)
        if enabled_for_executor and getattr(self, "_compact915_sample_future", None):
            if method == "execute_model":
                # Its receiver either consumes T before use or posts it after
                # forward and before sending the new intermediate tensors.
                clear_latest(self)
            else:
                flush(self)

        sampling = enabled_for_executor and method == "sample_tokens"
        response = collective_rpc(
            self,
            method,
            timeout=timeout,
            args=args,
            kwargs=kwargs,
            non_block=sampling or non_block,
            unique_reply_rank=unique_reply_rank,
            kv_output_aggregator=kv_output_aggregator,
        )
        if sampling:
            self._compact915_feedback_timeout = timeout
            self._compact915_sample_future = response
            response._compact915_executor_owner = self
            if not non_block:
                return response.result()
        return response

    @wraps(shutdown)
    def stop_executor(self):
        try:
            if (
                hasattr(self, "_compact915_feedback_timeout")
                and (
                    getattr(self, "_compact915_sample_future", None)
                    or self.futures_queue
                )
                and not self.is_failed
                and not getattr(self, "shutting_down", False)
                and self.rpc_broadcast_mq is not None
            ):
                flush(self)
        finally:
            clear_latest(self)
            shutdown(self)

    return (
        patch(config_cls, "max_concurrent_batches", compact915_queue_depth),
        patch(executor_cls, "__init__", initialize_executor, ("self", "vllm_config")),
        patch(
            executor_cls, "collective_rpc", collective, ("self", "method", "non_block")
        ),
        patch(executor_cls, "shutdown", stop_executor, ("self",)),
        patch(future_cls, "result", wait_for_result, ("self", "timeout")),
    )


def install_compact915_patches() -> bool:
    """Install once per vLLM 0.24 general-plugin process when requested."""
    from vllm_fl.models.hy4.compact915 import compact915_enabled

    if not compact915_enabled():
        return False

    import torch
    from packaging.version import Version

    from vllm import __version__

    if Version(__version__).public != "0.24.0":
        raise RuntimeError(f"HY4 compact915 requires vLLM 0.24.0, found {__version__}")

    from vllm.config import VllmConfig
    from vllm.distributed.parallel_state import get_pp_group
    from vllm.platforms import current_platform
    from vllm.v1.executor.multiproc_executor import FutureWrapper, MultiprocExecutor

    from vllm_fl.patches.hy4_compact915_scheduler import Compact915Scheduler
    from vllm_fl.worker.model_runner import ModelRunnerFL
    from vllm_fl.worker.worker import WorkerFL

    patches = (
        *_engine_patches(
            VllmConfig,
            MultiprocExecutor,
            FutureWrapper,
            Compact915Scheduler,
            compact915_enabled,
        ),
        *feedback_patches(
            ModelRunnerFL,
            WorkerFL,
            compact915_enabled,
            torch,
            current_platform.torch_device_fn,
            get_pp_group,
        ),
    )
    return bool(bind_patches(patches))
