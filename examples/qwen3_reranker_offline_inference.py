# Copyright (c) 2026 BAAI. All rights reserved.

"""Offline Qwen3-Reranker-8B scoring with vllm-plugin-FL on MUSA.

Validated environment:
- Moore Threads MTT S5000, single card (``tensor_parallel_size=1``)
- Official MUSA vLLM 0.28 image
  ``registry.mthreads.com/mcconline/vllm-openai:v0.28.0-amd64-ph1-musa5.2.0``
  (Torch/TorchMUSA 2.11, MUSA SDK 5.2) with ``vllm-plugin-FL`` loaded
  (``VLLM_PLUGINS=fl``), FlagGems installed, the pinned FlagGems-vllm
  provider installed, and the FlagTree MUSA runtime available
- Graph mode (``enforce_eager=False``) with the FlagGems-vllm TLE attention
  backend
- Requires matching FlagGems, FlagGems-vllm and FlagTree 3.6 TLE builds; the
  stock MUSA vLLM 0.28 image does not ship them. See ``docs/usage/musa.md``
  for the dependency requirements and release pinning policy.

Environment variables:
- ``MODEL_PATH``: local Qwen3-Reranker-8B directory or Hugging Face model id.
  The default is ``Qwen/Qwen3-Reranker-8B``; download or mount the weights first.
- ``GPU_MEMORY_UTILIZATION``: optional vLLM memory fraction (default ``0.85``).
- ``VLLM_FL_USE_FLAGGEMS_ATTN=1`` enables the FlagGems-vllm attention backend.
- ``VLLM_FL_PREFER_ENABLED=1`` and ``GEMS_VENDOR=mthreads`` select the FL MUSA
  dispatch stack.

Example:
    VLLM_PLUGINS=fl USE_FLAGGEMS=1 VLLM_FL_PREFER_ENABLED=1 \
        GEMS_VENDOR=mthreads VLLM_FL_USE_FLAGGEMS_ATTN=1 \
        MODEL_PATH=/models/Qwen3-Reranker-8B \
        python examples/qwen3_reranker_offline_inference.py
"""

from __future__ import annotations

import os

from vllm import LLM
from vllm.logger import init_logger

logger = init_logger(__name__)

_QWEN3_RERANKER_CHAT_TEMPLATE = (
    """{%- set instruction = messages
    | selectattr("role", "eq", "system")
    | map(attribute="content")
    | first
    | default("Given a web search query, retrieve relevant passages that answer the query") -%}
{%- set query_text = messages
    | selectattr("role", "eq", "query")
    | map(attribute="content")
    | first -%}
{%- set document_text = messages
    | selectattr("role", "eq", "document")
    | map(attribute="content")
    | first -%}
<|im_start|>system
"""
    "Judge whether the Document meets the requirements based on the Query and "
    'the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n"
    """<|im_start|>user
<Instruct>: {{ instruction }}
<Query>: {{ query_text }}
<Document>: {{ document_text }}<|im_end|>
<|im_start|>assistant
<think>

</think>


"""
)


def main() -> None:
    model = os.environ.get("MODEL_PATH", "Qwen/Qwen3-Reranker-8B")
    gpu_memory_utilization = float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.85"))

    llm = LLM(
        model=model,
        runner="pooling",
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=32768,
        max_num_seqs=512,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_prefix_caching=False,
        enforce_eager=False,
        seed=0,
        chat_template=_QWEN3_RERANKER_CHAT_TEMPLATE,
        hf_overrides={
            "architectures": ["Qwen3ForSequenceClassification"],
            "classifier_from_token": ["no", "yes"],
            "is_original_qwen3_reranker": True,
        },
    )

    query = "What is the capital of France?"
    documents = [
        "Paris is the capital of France.",
        "Berlin is the capital of Germany.",
    ]
    outputs = llm.score(query, documents)
    for document, output in zip(documents, outputs):
        logger.info("score=%.6f document=%r", output.outputs.score, document)


if __name__ == "__main__":
    main()
