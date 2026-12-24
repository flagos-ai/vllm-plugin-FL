# Copyright (c) 2026 BAAI. All rights reserved.
"""GLM DSA model construction on vLLM 0.24."""

from vllm.model_executor.models.deepseek_v2 import GlmMoeDsaForCausalLM

from vllm_fl.patches.glm_5_2 import (
    patch_glm5_2_router_fp32,
    uses_shared_glm_indexer,
)
from vllm_fl.patches.glm_sparse_mla import (
    install_sparse_mla_bridges,
    mark_sparse_worker,
)


class GlmMoeDsaFLForCausalLM(GlmMoeDsaForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        sparse_bridge = False
        if uses_shared_glm_indexer(vllm_config):
            patch_glm5_2_router_fp32()
            sparse_bridge = install_sparse_mla_bridges()
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if sparse_bridge:
            mark_sparse_worker(vllm_config)
