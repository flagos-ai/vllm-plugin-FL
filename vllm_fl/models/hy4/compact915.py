# SPDX-License-Identifier: Apache-2.0
"""Explicit activation and compatibility checks for the HY4 C550 profile."""

import os

COMPACT915_ENV = "VLLM_FL_HY4_COMPACT915"


def is_hy4_config(vllm_config) -> bool:
    model = getattr(vllm_config, "model_config", None)
    text_config = getattr(model, "hf_text_config", None)
    return getattr(text_config, "model_type", None) == "hy_v4" or (
        "HYV4ForCausalLM" in (getattr(model, "architectures", None) or ())
    )


def compact915_enabled(vllm_config=None) -> bool:
    return os.environ.get(COMPACT915_ENV) == "1" and (
        vllm_config is None or is_hy4_config(vllm_config)
    )


def final_enabled() -> bool:
    """The model-specific kernels are opt-in even for compact915."""
    return compact915_enabled() and os.environ.get("VLLM_FL_HY4_FINAL") == "1"


def validate_compact915_config(vllm_config, vendor: str) -> None:
    if not compact915_enabled():
        return
    if not is_hy4_config(vllm_config) or vendor != "metax":
        raise ValueError(f"{COMPACT915_ENV}=1 requires HY4 on MetaX C550")

    from vllm import __version__
    from vllm.config import CUDAGraphMode

    if __version__.split("+", 1)[0] != "0.24.0":
        raise ValueError("HY4 compact915 requires the vLLM 0.24.0 V1 runtime")
    parallel = vllm_config.parallel_config
    if (
        parallel.tensor_parallel_size,
        parallel.pipeline_parallel_size,
        parallel.nnodes,
    ) != (8, 2, 2) or parallel.distributed_executor_backend != "mp":
        raise ValueError("HY4 compact915 requires two hosts with TP8/PP2 and mp")
    if (
        parallel.data_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.enable_dbo
        or vllm_config.use_v2_model_runner
        or vllm_config.speculative_config is not None
    ):
        raise ValueError(
            "HY4 compact915 requires V1 without DP, context parallelism, "
            "DBO, or speculative decoding"
        )
    if vllm_config.scheduler_config.async_scheduling is False:
        raise ValueError("HY4 compact915 requires asynchronous scheduling")
    if (
        vllm_config.model_config.enforce_eager
        or vllm_config.compilation_config.cudagraph_mode
        != CUDAGraphMode.FULL_DECODE_ONLY
    ):
        raise ValueError("HY4 compact915 requires FULL_DECODE_ONLY CUDA Graphs")
