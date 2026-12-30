# Copyright (c) 2026 BAAI. All rights reserved.

"""FL runtime hooks around the native vLLM NVIDIA worker.

Keep this module independent of the copied multi-vendor worker so NVIDIA
inherits upstream worker and model-runner changes without legacy imports.
"""

from vllm.logger import init_logger
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.gpu_worker import Worker as NativeGPUWorker

from vllm_fl.dispatch.nvidia_io import (
    _install_native_runner_io_methods,
    call_worker_step,
)
from vllm_fl.worker.runtime import _initialize_fl_runtime

logger = init_logger(__name__)


class NvidiaWorkerFL(NativeGPUWorker):
    """Thin FL wrapper around vLLM's target-version NVIDIA worker.

    NVIDIA inherits the upstream GPU worker and model runner;
    the plugin only installs its dispatch hooks before model construction.
    Keeping this as a delegating wrapper prevents the plugin worker from
    drifting from upstream CUDA behavior in future vLLM releases.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fl_io_dump_initialized = False
        _initialize_fl_runtime(self.rank, nvidia_worker=self)

    def init_device(self):
        from vllm.platforms import current_platform

        if current_platform.dist_backend == "flagcx":
            from vllm_fl.distributed.nvidia_communicator import require_flagcx_backend

            require_flagcx_backend()
        super().init_device()

        from vllm_fl.patches.qsa_cache_hint import patch_qsa_cache_hint

        if patch_qsa_cache_hint(self.model_config, self.device):
            logger.info("Applied the FlagTree 3.6 Hopper QSA K-cache hint workaround")

    def _ensure_io_dump_initialized(self) -> None:
        """Enable IO dumping on the first execution after model loading."""
        if self._fl_io_dump_initialized:
            return

        from vllm_fl.dispatch.io_dumper import (
            init_io_dump_from_env,
            is_dump_enabled,
            register_io_module_hooks,
        )

        init_io_dump_from_env(getattr(self.model_config, "enforce_eager", False))
        if is_dump_enabled():
            _install_native_runner_io_methods(self.model_runner)
            register_io_module_hooks(self.model_runner.get_model())
            logger.info("Enabled FL IO dumping for the native NVIDIA model runner")
        self._fl_io_dump_initialized = True

    def sample_tokens(
        self, grammar_output: "GrammarOutput | None"
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        self._ensure_io_dump_initialized()
        return call_worker_step(super().sample_tokens, grammar_output)

    def execute_model(
        self, scheduler_output: "SchedulerOutput"
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        self._ensure_io_dump_initialized()
        return call_worker_step(super().execute_model, scheduler_output)
