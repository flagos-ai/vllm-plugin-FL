# SPDX-License-Identifier: Apache-2.0
"""GLM-5.2 model entry point for MetaX."""

from vllm.model_executor.models.deepseek_v2 import (
    GlmMoeDsaForCausalLM as VllmGlmMoeDsaForCausalLM,
)

from vllm_fl.patches.glm_moe_dsa_v024 import apply_model_patches

apply_model_patches()


class GlmMoeDsaForCausalLM(VllmGlmMoeDsaForCausalLM):
    pass
