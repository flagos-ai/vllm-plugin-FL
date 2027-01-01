# SPDX-License-Identifier: Apache-2.0
"""Run DeepSeek-V4-Flash-0731-FlagOS-W8A8 on eight Ascend devices.

python examples/deepseek_v4_flagos_w8a8.py /path/to/checkpoint [--graph]
"""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--graph", action="store_true", help="Capture V2 decode graphs")
    args = parser.parse_args()
    config = json.loads((args.model / "config.json").read_text())
    quant = config.get("quantization_config") or {}
    if (
        config.get("model_type") != "deepseek_v4"
        or quant.get("quant_method") != "compressed-tensors"
        or quant.get("format") != "int-quantized"
    ):
        parser.error("Expected a FlagOS compressed-tensors DeepSeek V4 W8A8 checkpoint")

    os.environ.update(
        VLLM_PLUGINS="fl",
        VLLM_FL_PLATFORM="ascend",
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_FL_PER_OP="moe_sum=reference;rotary_embedding=reference",
        USE_FLAGGEMS="1",
        VLLM_FL_FLAGOS_WHITELIST="sigmoid,paged_scatter_triton",
        HCCL_OP_EXPANSION_MODE="AIV",
    )
    from vllm import LLM, SamplingParams

    options = {}
    if args.graph:
        options["compilation_config"] = dict(
            mode=0,
            backend="eager",
            cudagraph_mode="FULL_DECODE_ONLY",
            cudagraph_capture_sizes=[1, 2],
            max_cudagraph_capture_size=2,
        )
    llm = LLM(
        model=str(args.model),
        tensor_parallel_size=8,
        dtype="bfloat16",
        block_size=256,
        max_model_len=4352 if args.graph else 128,
        max_num_batched_tokens=128,
        max_num_seqs=2,
        enforce_eager=not args.graph,
        enable_prefix_caching=False,
        kernel_config=dict(enable_jit_warmup=False),
        **options,
    )
    outputs = llm.generate(
        ["The capital of France is"], SamplingParams(temperature=0, max_tokens=12)
    )
    print(outputs[0].outputs[0].text)


if __name__ == "__main__":
    main()
