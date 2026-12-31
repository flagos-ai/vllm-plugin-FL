# Copyright (c) 2026 BAAI. All rights reserved.
"""Run a trusted, decoded MiMo-V2.6-Flash-RL text checkpoint on Ascend.

Usage: python examples/mimo_v26_flash_rl_ascend.py /path/to/bf16-text [--graph]

The checkpoint must have BF16 expert weights and separate Q/K/V projections.
Its config must retain the MiMo AutoConfig mapping and omit quantization_config.
The published mixed FP8/MXFP4 shards cannot be passed to this example directly.
"""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--graph",
        action="store_true",
        help="Capture one- and two-request decode graphs",
    )
    args = parser.parse_args()
    config = json.loads((args.model / "config.json").read_text())
    if (
        config.get("quantization_config") is not None
        or config.get("attention_projection_layout") != "split"
        or config.get("dtype") != "bfloat16"
    ):
        parser.error("Expected a decoded BF16 text checkpoint with split Q/K/V")

    os.environ.update(
        VLLM_PLUGINS="fl",
        VLLM_FL_PLATFORM="ascend",
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_FL_PER_OP="moe_sum=reference;rotary_embedding=reference",
        USE_FLAGGEMS="1",
        VLLM_FL_FLAGOS_WHITELIST="sigmoid",
    )
    from vllm import LLM, SamplingParams

    options = {}
    if args.graph:
        options["compilation_config"] = {
            "mode": "NONE",
            "backend": "eager",
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2],
            "max_cudagraph_capture_size": 2,
        }
    llm = LLM(
        model=str(args.model),
        trust_remote_code=True,
        tensor_parallel_size=16,
        enforce_eager=not args.graph,
        max_model_len=2048,
        max_num_seqs=2,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.9,
        enable_prefix_caching=False,
        **options,
    )
    tokenizer = llm.get_tokenizer()
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        for question in (
            "What is 7 plus 8? Answer with just the number.",
            "What is the capital of France? Give only the city name.",
        )
    ]
    for response in llm.generate(prompts, SamplingParams(temperature=0, max_tokens=32)):
        print(response.outputs[0].text)


if __name__ == "__main__":
    main()
