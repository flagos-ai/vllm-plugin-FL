from functools import lru_cache
from importlib import import_module

import torch


@lru_cache(maxsize=1)
def _kernels_available() -> bool:
    module_name = "flag_gems.runtime.backend._iluvatar.deprecated.paged_gqa_attention"
    try:
        kernels = import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name is not None and (
            exc.name == module_name or module_name.startswith(exc.name + ".")
        ):
            return False
        raise
    return getattr(kernels, "MASKS_UNUSED_KV_TAIL", False)


def supports_paged_attention(config, selector) -> bool:
    model = None if config is None else config.model_config
    if model is None or not model.enforce_eager:
        return False
    return (
        selector.attn_type == "decoder"
        and selector.dtype == torch.bfloat16
        and selector.head_size in (64, 128, 256)
        and selector.kv_cache_dtype in (None, "auto", "bfloat16")
        and not selector.has_sink
        and not selector.use_mm_prefix
        and not selector.use_non_causal
        and not selector.use_batch_invariant
        and not selector.use_kv_connector
        and not selector.use_per_head_quant_scales
        and config.speculative_config is None
        and config.parallel_config.decode_context_parallel_size == 1
        and config.parallel_config.prefill_context_parallel_size == 1
        and _kernels_available()
    )
