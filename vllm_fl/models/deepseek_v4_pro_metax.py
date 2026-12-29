# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Opt-in DeepSeek-V4-Pro integration for the native MetaX vLLM 0.28 platform."""

import os

ARCHITECTURE = "DeepseekV4ProFLForCausalLM"
PLUGIN = "fl_deepseek_v4_pro"


def register() -> None:
    """Register only the new alias, leaving other DeepSeek-V4 users unchanged."""
    # vLLM discovers *all* general plugins when the allowlist is unset.
    if PLUGIN not in os.environ.get("VLLM_PLUGINS", "").split(","):
        return

    from vllm.model_executor.models import ModelRegistry
    from vllm.platforms import current_platform

    if type(current_platform).__module__.split(".")[0] != "vllm_metax":
        raise RuntimeError("DeepSeek-V4-Pro W8A8 requires the native metax platform")

    if os.environ.get("FL_DSV4_K7B_ROOT"):
        # PP scheduling and the metadata graph use the canonical architecture.
        # The K7b runner installs FL dispatch after native model.load_weights().
        from vllm_fl.models.deepseek_v4_k7b.worker import (
            check_runtime,
            register_components,
        )

        check_runtime()
        register_components()
        return

    ModelRegistry.register_model(
        ARCHITECTURE, f"vllm_fl.models.deepseek_v4_pro_metax_model:{ARCHITECTURE}"
    )


def validate_config(config) -> None:
    """Fail before allocating a stage with an incompatible execution plan."""
    parallel = config.parallel_config
    layout = (
        parallel.tensor_parallel_size,
        parallel.pipeline_parallel_size,
        parallel.data_parallel_size,
    )
    if layout != (8, 4, 1):
        raise ValueError("DeepSeek-V4-Pro requires TP8, PP4 and DP1")

    model = config.model_config
    hf = model.hf_config
    if (hf.hidden_size, hf.hc_mult, hf.num_hidden_layers) != (7168, 4, 61):
        raise ValueError("Expected the 61-layer, four-stream DeepSeek-V4-Pro")
    if model.quantization != "compressed-tensors":
        raise ValueError("Expected compressed-tensors W8A8 weights")
    if config.cache_config.cache_dtype != "bfloat16":
        raise ValueError("Use --kv-cache-dtype bfloat16")
    if not model.enforce_eager or config.speculative_config is not None:
        raise ValueError("Use eager mode without speculative decoding")
    if config.scheduler_config.long_prefill_token_threshold != 1:
        raise ValueError("This native sparse path requires one-token prefill chunks")


def expand_streams(embeddings):
    """Materialize the first layer's four independent BF16 residual streams."""
    if embeddings.ndim != 2 or embeddings.shape[1] != 7168:
        raise ValueError("Expected input embeddings with shape [tokens, 7168]")
    # A stride-zero view alone cannot be flattened by the native pre-norm GEMM.
    return embeddings.unsqueeze(1).expand(-1, 4, -1).contiguous()
