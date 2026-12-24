from functools import lru_cache
from importlib.util import find_spec

import torch

_KERNEL_MODULES = {
    "iluvatar": (
        "flag_gems.utils.fast_launcher",
        "flag_gems.utils.quant_config",
        "flag_gems.utils.quant_precondition",
        "flag_gems.utils.tile_solver",
        "flag_gems.runtime.backend._iluvatar.deprecated.paged_gqa_attention",
        "flag_gems.runtime.backend._iluvatar.deprecated.topp_sampling",
        "flag_gems.runtime.backend._iluvatar.ops.quant_gemm",
    ),
    "metax": (
        "flag_gems.utils.fast_launcher",
        "flag_gems.utils.quant_config",
        "flag_gems.utils.quant_precondition",
        "flag_gems.utils.tile_solver",
        "flag_gems.runtime.backend._metax.ops.quant_gemm",
        "flag_gems.runtime.backend._metax.deprecated.topk_topp_sampling",
        "flag_gems.runtime.backend._metax.deprecated.qk_rope_cache_kv",
    ),
}


@lru_cache(maxsize=None)
def has_minicpm5_kernels(vendor: str) -> bool:
    """Check the optional FlagGems modules before installing vendor hooks."""
    modules = _KERNEL_MODULES.get(vendor)
    if modules is None:
        return False
    try:
        return all(find_spec(name) is not None for name in modules)
    except ModuleNotFoundError:
        return False


_COMPILE_TAGS = {
    "iluvatar": "iluvatar_quant_k8v4_v7",
    "metax": "metax_quant_rope_v4",
}


def minicpm5_enabled(config, vendor: str) -> bool:
    additional = getattr(config, "additional_config", None)
    return (
        vendor in _COMPILE_TAGS
        and isinstance(additional, dict)
        and additional.get("_fl_compile_tag") == _COMPILE_TAGS[vendor]
        and supports_minicpm5(config)
    )


def mark_minicpm5_enabled(config, vendor: str) -> None:
    if config.additional_config is None:
        config.additional_config = {}
    config.additional_config["_fl_compile_tag"] = _COMPILE_TAGS[vendor]


def supports_minicpm5(vllm_config, model_config=None):
    model = model_config or getattr(vllm_config, "model_config", None)
    parallel = getattr(vllm_config, "parallel_config", None)
    hf_config = getattr(model, "hf_text_config", None) or getattr(model, "hf_config", None)
    geometry = (
        getattr(hf_config, "num_hidden_layers", None),
        getattr(hf_config, "hidden_size", None),
        getattr(hf_config, "intermediate_size", None),
        getattr(hf_config, "num_attention_heads", None),
        getattr(hf_config, "num_key_value_heads", None),
        getattr(hf_config, "head_dim", None),
        getattr(hf_config, "vocab_size", None),
    )
    return (
        geometry == (42, 2048, 6144, 16, 2, 128, 130560)
        and "LlamaForCausalLM" in (getattr(hf_config, "architectures", None) or ())
        and model.dtype == torch.bfloat16
        and not model.quantization
        and parallel is not None
        and parallel.tensor_parallel_size == 1
        and parallel.pipeline_parallel_size == 1
        and getattr(parallel, "decode_context_parallel_size", 1) == 1
        and getattr(vllm_config, "speculative_config", None) is None
    )
