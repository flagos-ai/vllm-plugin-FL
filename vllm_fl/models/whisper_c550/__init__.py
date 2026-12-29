# SPDX-License-Identifier: Apache-2.0
"""Opt-in Whisper-large-v3 encoder for the MetaX FL platform."""

import torch

from vllm.config import VllmConfig
from vllm.model_executor.models.whisper import (
    WhisperForConditionalGeneration as UpstreamWhisper,
)

from .conv import adapt_encoder


class WhisperForConditionalGeneration(UpstreamWhisper):
    """Retain vLLM's processor, decoder, weight mapper and speech interface."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_config
        parallel = vllm_config.parallel_config
        if (
            vllm_config.model_config.dtype == torch.float16
            and vllm_config.quant_config is None
            and parallel.tensor_parallel_size == parallel.pipeline_parallel_size == 1
            and config.num_mel_bins == 128
            and config.d_model == 1280
            and config.max_source_positions == 1500
            and config.encoder_layers == config.decoder_layers == 32
        ):
            adapt_encoder(self.model.encoder)
