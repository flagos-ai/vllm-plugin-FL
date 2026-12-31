# Copyright (c) 2026 BAAI. All rights reserved.
"""Run the upstream MiMo text model with a platform-selected DiffKV backend."""

from copy import copy

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.models.mimo_v2 import MiMoV2ForCausalLM as UpstreamMiMo

from vllm_fl.dispatch import resolve_op


class MiMoV2ForCausalLM(UpstreamMiMo):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        text = vllm_config.model_config.hf_text_config
        if (
            getattr(text, "model_type", None) != "mimo_v2"
            or getattr(text, "head_dim", None) != 192
            or getattr(text, "v_head_dim", None) != 128
            or not getattr(text, "add_swa_attention_sink_bias", False)
        ):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            return

        # Upstream clears the global window during decoder construction.
        # Keep that change and the per-model backend local to this instance.
        config = copy(vllm_config)
        config.cache_config = copy(config.cache_config)
        config.attention_config = copy(config.attention_config)
        config.attention_config.backend = resolve_op("mimo_diffkv_backend")(config)
        with set_current_vllm_config(config):
            super().__init__(vllm_config=config, prefix=prefix)
