# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Runtime defaults for Qwen3-Reranker-8B on MTT S5000."""

from __future__ import annotations

import torch

PROFILE = "qwen3-reranker-8b"
_MODEL_TYPE = "qwen3"
_ARCHITECTURES = ("Qwen3ForSequenceClassification",)
_HIDDEN_SIZE = 4096
_HEAD_DIM = 128


def _head_dim(hf_config) -> int | None:
    head_dim = getattr(hf_config, "head_dim", None)
    if head_dim is not None:
        return int(head_dim)
    hidden_size = getattr(hf_config, "hidden_size", None)
    num_heads = getattr(hf_config, "num_attention_heads", None)
    if hidden_size is not None and num_heads:
        return int(hidden_size) // int(num_heads)
    return None


def _supports_profile(config, platform, device_id: int = 0) -> bool:
    """Return whether the validated Qwen3-Reranker-8B profile is active."""
    if (
        getattr(platform, "device_type", None) != "musa"
        or getattr(platform, "vendor_name", None) != "mthreads"
        or not getattr(platform, "_use_upstream_musa_graph_runtime", False)
    ):
        return False

    torch_device_fn = getattr(platform, "torch_device_fn", None)
    if torch_device_fn is not None:
        try:
            device_name = torch_device_fn.get_device_name(device_id)
        except (AttributeError, RuntimeError):
            return False
        if "S5000" not in str(device_name).split():
            return False

    model_config = getattr(config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    parallel_config = getattr(config, "parallel_config", None)
    if model_config is None or hf_config is None or parallel_config is None:
        return False

    try:
        parallel = (
            int(parallel_config.tensor_parallel_size),
            int(getattr(parallel_config, "pipeline_parallel_size", 1)),
            int(getattr(parallel_config, "data_parallel_size", 1)),
        )
    except (AttributeError, TypeError, ValueError):
        return False

    return not (
        getattr(hf_config, "model_type", None) != _MODEL_TYPE
        or tuple(getattr(hf_config, "architectures", None) or ()) != _ARCHITECTURES
        or not getattr(hf_config, "is_original_qwen3_reranker", False)
        or getattr(hf_config, "hidden_size", None) != _HIDDEN_SIZE
        or _head_dim(hf_config) != _HEAD_DIM
        or parallel != (1, 1, 1)
        or getattr(model_config, "dtype", None) != torch.bfloat16
        or getattr(model_config, "runner_type", None) != "pooling"
        or getattr(model_config, "quantization", None) is not None
    )


def apply_compilation_overrides(config, platform) -> bool:
    """Preserve the native 0.28 fusion shape for the validated profile."""
    if not _supports_profile(config, platform):
        return False
    compilation = getattr(config, "compilation_config", None)
    if compilation is None:
        return True
    compile_config = getattr(compilation, "inductor_compile_config", None)
    if isinstance(compile_config, dict):
        # The global MUSA guard disables horizontal fusion for memory safety.
        # This validated profile restores the native fused-kernel shape while
        # keeping combo-kernel autotuning disabled to avoid warmup OOM.
        compile_config["combo_kernels"] = True
        compile_config["benchmark_combo_kernel"] = False
    return True


def supports_ir_priority_profile(config, platform) -> bool:
    """Return whether the profile requests its native IR op priority."""
    return _supports_profile(config, platform)


def apply_worker_defaults(config, platform, rank: int) -> bool:
    """Install profile-scoped operator routing before model construction."""
    from vllm_fl.ops.layernorm import set_native_rmsnorm_hidden_sizes

    if _supports_profile(config, platform, rank):
        set_native_rmsnorm_hidden_sizes((_HEAD_DIM,))
        return True
    set_native_rmsnorm_hidden_sizes(())
    return False


__all__ = [
    "PROFILE",
    "apply_compilation_overrides",
    "apply_worker_defaults",
    "supports_ir_priority_profile",
]
