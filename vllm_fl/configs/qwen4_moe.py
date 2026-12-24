# SPDX-License-Identifier: Apache-2.0
"""Read Qwen4 MoE with the Qwen4-Exp configuration in Transformers 5.17."""

from transformers import Qwen4ExpConfig


class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        # Match vLLM's upstream Qwen4 adapter without changing AutoConfig's
        # Qwen4ExpConfig class or the original nested checkpoint dictionaries.
        config_dict = dict(config_dict)
        for section in ("text", "vision"):
            key = f"{section}_config"
            if isinstance(config_dict.get(key), dict):
                config_dict[key] = dict(
                    config_dict[key], model_type=f"qwen4_exp_{section}"
                )
        # Text-only requests use ordinary position IDs, as in vLLM's
        # Qwen4ExpForCausalLMConfig. Keep the checkpoint dictionary intact.
        text = config_dict.get("text_config")
        if isinstance(text, dict) and text.get("rope_parameters"):
            rope = dict(text["rope_parameters"])
            rope.pop("mrope_section", None)
            rope.pop("mrope_interleaved", None)
            text["rope_parameters"] = rope
        return super().from_dict(config_dict, **kwargs)
