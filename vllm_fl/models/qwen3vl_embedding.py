# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Runtime defaults for Qwen3-VL-Embedding-8B on one MTT S5000."""

from __future__ import annotations

import torch

import vllm
from vllm.config import CompilationMode, CUDAGraphMode
from vllm.logger import init_logger

logger = init_logger(__name__)

PROFILE = "qwen3vl-embedding-8b"
_TEXT_HIDDEN_SIZE = 4096
_TEXT_HEAD_DIM = 128
_VISION_HIDDEN_SIZE = 1152


def _profile_options(config):
    options = getattr(config, "additional_config", None)
    return options if isinstance(options, dict) else {}


def _profile_name(config):
    model_config = getattr(config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    return _profile_options(config).get(
        "flagos_profile", getattr(hf_config, "flagos_profile", None)
    )


def _profile_platform_inputs(config, platform):
    """Return config objects when the profile selection and platform match."""
    if _profile_name(config) != PROFILE:
        return None
    model_config = getattr(config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    parallel_config = getattr(config, "parallel_config", None)
    if model_config is None or hf_config is None or parallel_config is None:
        return None
    if (
        getattr(platform, "device_type", None) != "musa"
        or getattr(platform, "vendor_name", None) != "mthreads"
        or (
            parallel_config.tensor_parallel_size,
            parallel_config.pipeline_parallel_size,
            parallel_config.data_parallel_size,
        )
        != (1, 1, 1)
        or getattr(model_config, "dtype", None) != torch.bfloat16
        or getattr(model_config, "runner_type", None) != "pooling"
        or getattr(model_config, "quantization", None) is not None
    ):
        return None
    return model_config, hf_config


def _runtime_supported(platform, device_id=0, *, log_skip=True):
    """Check the MUSA toolchain and device generation validated for the profile."""
    # The model, device, dtype, runner and parallelism checks above are the
    # capability part of this gate.  What remains is the toolchain: Inductor
    # generating MUSA code and the graph wrapper replaying it can only
    # be proven by capturing a graph, which allocates device memory and runs
    # kernels during config finalisation - a side effect this early is not
    # acceptable, so the validated runtime is pinned instead.  Patch rebuilds
    # of the same TorchMUSA 2.11 / MUSA 5.2 line stay accepted; a different
    # major/minor line or SDK generation falls back to the platform defaults.
    torch_base, _, torch_local = torch.__version__.partition("+")
    try:
        torch_major_minor = tuple(int(part) for part in torch_base.split(".")[:2])
    except ValueError:
        torch_major_minor = None
    if (
        vllm.__version__.split("+", 1)[0] != "0.28.0"
        or torch_major_minor != (2, 11)
        or not torch_local.startswith("musa5.2")
    ):
        if log_skip:
            logger.info("Qwen3-VL profile skipped on an unvalidated runtime")
        return False
    try:
        device_name = platform.torch_device_fn.get_device_name(device_id)
    except (AttributeError, RuntimeError):
        if log_skip:
            logger.info(
                "Qwen3-VL profile skipped because the MUSA device is unavailable"
            )
        return False
    if "S5000" not in device_name.split():
        if log_skip:
            logger.info("Qwen3-VL profile skipped on an unsupported MUSA device")
        return False
    return True


def _text_config_head_dim(text_config):
    if text_config is None:
        return None
    head_dim = getattr(text_config, "head_dim", None)
    if head_dim is not None:
        return int(head_dim)
    hidden_size = getattr(text_config, "hidden_size", None)
    num_heads = getattr(text_config, "num_attention_heads", None)
    if hidden_size is not None and num_heads:
        return int(hidden_size) // int(num_heads)
    return None


def _text_head_dim(hf_config):
    text_config = getattr(hf_config, "text_config", None)
    return _text_config_head_dim(text_config)


def _supports_profile(config, platform, device_id=0):
    """Check the exact export and runtime that were validated on S5000."""
    inputs = _profile_platform_inputs(config, platform)
    if inputs is None:
        return False
    _, hf_config = inputs
    text_config = getattr(hf_config, "text_config", None)
    vision_config = getattr(hf_config, "vision_config", None)
    return not (
        text_config is None
        or vision_config is None
        or getattr(hf_config, "model_type", None) != "qwen3_vl"
        or tuple(getattr(hf_config, "architectures", None) or ())
        != ("Qwen3VLForConditionalGeneration",)
        or getattr(text_config, "hidden_size", None) != _TEXT_HIDDEN_SIZE
        or _text_head_dim(hf_config) != _TEXT_HEAD_DIM
        or getattr(vision_config, "hidden_size", None) != _VISION_HIDDEN_SIZE
        or not _runtime_supported(platform, device_id)
    )


def _is_profile_text_config(config, platform, device_id=0):
    """Recognize vLLM's ``with_hf_config(text_config)`` child of this profile.

    Qwen3-VL builds its language model from a child ``VllmConfig`` whose
    ``hf_config`` is ``Qwen3VLTextConfig``. That child no longer satisfies the
    top-level export check, but resolving it must not clear the selectors that
    the parent engine installed for the same model.
    """
    inputs = _profile_platform_inputs(config, platform)
    if inputs is None:
        return False
    _, hf_config = inputs
    return (
        getattr(hf_config, "model_type", None) == "qwen3_vl_text"
        and getattr(hf_config, "hidden_size", None) == _TEXT_HIDDEN_SIZE
        and _text_config_head_dim(hf_config) == _TEXT_HEAD_DIM
        and _runtime_supported(platform, device_id, log_skip=False)
    )


def apply_platform_defaults(config, platform):
    """Apply validated graph defaults and attention/KV routes for this profile."""
    from vllm_fl.patches.musa_flash_attn import (
        set_profile_flaggems_attention,
        set_profile_flaggems_kvcache,
    )

    if _supports_profile(config, platform):
        set_profile_flaggems_attention(True)
        set_profile_flaggems_kvcache(True)

        compilation = config.compilation_config
        if compilation.cudagraph_mode is None:
            compilation.cudagraph_mode = CUDAGraphMode.PIECEWISE
        if compilation.mode != CompilationMode.NONE:
            compilation.inductor_compile_config["triton.max_tiles"] = 1
        return True

    # Child text-config resolution belongs to the active parent profile and
    # must preserve its routes. Any other config is a separate selection and
    # clears process-wide profile state so a later engine cannot inherit it.
    if not _is_profile_text_config(config, platform):
        set_profile_flaggems_attention(False)
        set_profile_flaggems_kvcache(False)
    return False


def apply_compilation_overrides(config, platform) -> bool:
    """Preserve the native 0.28 Inductor fusion shape for this profile.

    PlatformFL disables Inductor horizontal fusion on MUSA as a global
    memory-safety guard. The validated Qwen3-VL profile matches the vendor
    0.28 baseline, which keeps horizontal fusion enabled; restoring it here
    preserves the native q/k RMSNorm + MRoPE Torch Compile kernels.
    """
    if not (
        _supports_profile(config, platform)
        or _is_profile_text_config(config, platform)
    ):
        return False
    compilation = getattr(config, "compilation_config", None)
    if (
        compilation is None
        or getattr(compilation, "mode", CompilationMode.NONE) == CompilationMode.NONE
    ):
        return True
    compile_config = getattr(compilation, "inductor_compile_config", None)
    if isinstance(compile_config, dict):
        compile_config["triton.max_tiles"] = 1
        compile_config["combo_kernels"] = True
        compile_config["benchmark_combo_kernel"] = True
    return True


def apply_worker_defaults(config, platform, rank):
    """Install model-scoped MUSA patches before model construction."""
    from vllm_fl.ops.layernorm import set_native_rmsnorm_hidden_sizes
    from vllm_fl.patches.musa_flash_attn import (
        set_profile_flaggems_attention,
        set_profile_flaggems_kvcache,
    )

    if not _supports_profile(config, platform, rank):
        set_native_rmsnorm_hidden_sizes(())
        set_profile_flaggems_attention(False)
        set_profile_flaggems_kvcache(False)
        from vllm_fl.patches import musa_mrope_cache, musa_unquantized_gemm

        if musa_mrope_cache._installed:
            musa_mrope_cache.unapply_musa_mrope_cache_patch()
        if musa_unquantized_gemm._installed:
            musa_unquantized_gemm.unapply_musa_unquantized_gemm_patch()
        return False

    from vllm_fl.patches import musa_mrope_cache, musa_unquantized_gemm

    mrope_cache_was_installed = musa_mrope_cache._installed
    if not musa_mrope_cache.apply_musa_mrope_cache_patch():
        raise RuntimeError("Qwen3-VL profile: MRoPE host-cache patch did not install")
    try:
        if not musa_unquantized_gemm.apply_musa_unquantized_gemm_patch():
            raise RuntimeError(
                "Qwen3-VL profile: unquantized-GEMM patch did not install"
            )
    except Exception:
        if not mrope_cache_was_installed:
            musa_mrope_cache.unapply_musa_mrope_cache_patch()
        raise
    set_native_rmsnorm_hidden_sizes((_TEXT_HEAD_DIM,))
    set_profile_flaggems_attention(True)
    set_profile_flaggems_kvcache(True)
    return True


__all__ = [
    "PROFILE",
    "apply_compilation_overrides",
    "apply_platform_defaults",
    "apply_worker_defaults",
]
