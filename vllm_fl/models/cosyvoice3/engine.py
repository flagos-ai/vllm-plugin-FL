# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Attach vLLM to one CosyVoice3 instance with a pre-exported speech LM."""

import json
import threading
import types
from pathlib import Path

from .driver import drive
from .policy import FSQ, VOCAB


def load(model_dir):
    import torch
    from cosyvoice.cli.cosyvoice import AutoModel
    from vllm import EngineArgs, LLMEngine, ModelRegistry, SamplingParams
    from vllm.config import CompilationConfig, CUDAGraphMode

    from .onset import SpeechOnset

    model_dir = Path(model_dir).resolve()
    speech = model_dir / "vllm"
    config = json.loads((speech / "config.json").read_text())
    if config.get("vocab_size") != VOCAB:
        raise ValueError("Expected a pre-exported CosyVoice3 speech LM (6761 tokens)")
    if "CosyVoice2ForCausalLM" in config.get("architectures", []):
        ModelRegistry.register_model(
            "CosyVoice2ForCausalLM", "cosyvoice.vllm.cosyvoice2:CosyVoice2ForCausalLM"
        )
    model = AutoModel(
        model_dir=str(model_dir), load_vllm=False, load_trt=False, fp16=True
    )
    if type(model).__name__ != "CosyVoice3" or model.sample_rate != 24000:
        raise ValueError("Expected CosyVoice3 at 24 kHz")
    llm = model.model.llm
    stops = frozenset(llm.stop_token_ids)
    if stops != frozenset(range(FSQ, VOCAB)) or llm.vllm_output_queue:
        raise ValueError("Unexpected speech stop IDs or outstanding requests")
    args = EngineArgs(
        model=str(speech),
        skip_tokenizer_init=True,
        enable_prompt_embeds=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.2,
        logits_processors=[SpeechOnset],
        compilation_config=CompilationConfig(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
        ),
    )
    llm.vllm = LLMEngine.from_engine_args(args)
    pc = llm.vllm.vllm_config.parallel_config
    if (
        pc.pipeline_parallel_size != 1
        or pc.tensor_parallel_size != 1
        or "vllm_fl" not in str(pc.worker_cls)
    ):
        raise RuntimeError("Expected one FL worker on MetaX")
    llm.lock = threading.Lock()
    # Only the embedding is needed locally once generation runs in vLLM.
    del llm.llm.model.model.layers

    @torch.inference_mode()
    def cooperative(self, lm_input, sampling, min_len, max_len, uuid):
        params = SamplingParams(
            top_k=sampling,
            stop_token_ids=self.stop_token_ids,
            min_tokens=min_len,
            max_tokens=max_len,
        )
        prompt = {"prompt_embeds": lm_input.squeeze(0).to(torch.bfloat16)}
        yield from drive(self, uuid, prompt, params, max_len, stops)

    llm.inference_wrapper = types.MethodType(cooperative, llm)
    decoder = model.model.flow.decoder
    original = decoder.forward

    def five_steps(mu, mask, n_timesteps, *args, **kwargs):
        return original(mu, mask, 5, *args, **kwargs)

    decoder.forward = five_steps
    return model
