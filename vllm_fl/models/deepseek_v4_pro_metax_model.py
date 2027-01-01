# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""MetaX V1 model adapter. Imported lazily by the vLLM model registry."""

from vllm_metax.models.deepseek_v4.metax.model import (
    DeepseekV4ForCausalLM,
    DeepseekV4Model,
)

from vllm.config import VllmConfig
from vllm.distributed import get_pp_group

from vllm_fl.models.deepseek_v4_pro_metax import expand_streams, validate_config


class _FourStreamModel(DeepseekV4Model):
    """Use the native multi-stream mHC path on the first PP stage too."""

    def forward(self, input_ids, positions, intermediate_tensors, inputs_embeds=None):
        if get_pp_group().is_first_rank:
            if inputs_embeds is None:
                inputs_embeds = self.embed_input_ids(input_ids)
            # The fused 2-D broadcast path may split 7168 into 64 segments
            # of 112 columns. The standard 3-D path reduces over 4 * 7168
            # columns, divisible into 64 segments of 448 full-width columns.
            inputs_embeds = expand_streams(inputs_embeds)
        return super().forward(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )


class DeepseekV4ProFLForCausalLM(DeepseekV4ForCausalLM):
    """Retain MetaX's W8A8 loader, MoE kernels, PP protocol and output head."""

    model_cls = _FourStreamModel

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        validate_config(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
