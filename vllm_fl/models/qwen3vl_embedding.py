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
        and _runtime_supported(platform, device_id, log_skip=False)
    )


def apply_platform_defaults(config, platform):
    """Apply validated graph defaults and attention/KV routes for this profile."""
    from vllm_fl.patches.musa_flash_attn import (
        set_profile_flaggems_attention,
        set_profile_flaggems_kvcache,
        set_profile_vendor_attention,
    )

    if _supports_profile(config, platform):
        set_profile_flaggems_attention(True)
        set_profile_vendor_attention(False)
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
        set_profile_vendor_attention(False)
        set_profile_flaggems_kvcache(False)
    return False


def apply_worker_defaults(config, platform, rank):
    """Install model-scoped MUSA patches before model construction."""
    from vllm_fl.patches.musa_flash_attn import (
        set_profile_flaggems_attention,
        set_profile_flaggems_kvcache,
        set_profile_vendor_attention,
    )

    if not _supports_profile(config, platform, rank):
        set_profile_flaggems_attention(False)
        set_profile_vendor_attention(False)
        set_profile_flaggems_kvcache(False)
        from vllm_fl.patches import musa_mrope_dispatch, musa_unquantized_gemm

        if musa_mrope_dispatch._installed:
            musa_mrope_dispatch.unapply_musa_mrope_dispatch_patch()
        if musa_unquantized_gemm._installed:
            musa_unquantized_gemm.unapply_musa_unquantized_gemm_patch()
        return False

    from vllm_fl.patches.musa_mrope_dispatch import (
        apply_musa_mrope_dispatch_patch,
    )
    from vllm_fl.patches.musa_unquantized_gemm import (
        apply_musa_unquantized_gemm_patch,
    )

    if not apply_musa_mrope_dispatch_patch():
        raise RuntimeError("Qwen3-VL profile: MRoPE dispatch patch did not install")
    if not apply_musa_unquantized_gemm_patch():
        from vllm_fl.patches.musa_mrope_dispatch import (
            unapply_musa_mrope_dispatch_patch,
        )

        unapply_musa_mrope_dispatch_patch()
        raise RuntimeError("Qwen3-VL profile: unquantized-GEMM patch did not install")
    set_profile_flaggems_attention(True)
    set_profile_vendor_attention(False)
    set_profile_flaggems_kvcache(True)
    return True


__all__ = ["PROFILE", "apply_platform_defaults", "apply_worker_defaults"]
