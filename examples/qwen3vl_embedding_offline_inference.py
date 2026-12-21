# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Offline embedding inference for Qwen3-VL-Embedding-8B.

The model is text-and-image capable, but its embedding forward pass is the
same for both modalities; this example only needs a text prompt to exercise
the full network, the MRoPE dispatch path and the KV-cache writer.

Tested configuration: Moore Threads S5000, BF16, tensor parallel 1,
vLLM 0.28 with TorchMUSA 2.11, PIECEWISE graph capture and the Inductor
compile backend, with the FlagTree 3.6 MUSA runtime (Triton 3.6.0) providing
the TLE attention primitives.  On that stack the plugin enables the optimised
Qwen3-VL profile through ``additional_config``.  The profile selects the
FlagGems-vllm MUSA TLE D=128 attention backend and the stride-aware KV-cache
writer; other hardware keeps the default platform behaviour.

Environment for the validated stack (the profile installs the MRoPE,
FlagGems-attention and FlagGems KV-cache routes itself, so only the platform
selection and FlagGems dispatch configuration are set here):

    export VLLM_PLUGINS=fl
    export USE_FLAGGEMS=1
    export GEMS_VENDOR=mthreads
    export VLLM_FL_USE_FLAGGEMS_ATTN=1
    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export VLLM_FL_FLAGOS_WHITELIST=attention_backend,rms_norm,rotary_embedding,mrope,silu_and_mul,add,alias,chunk,flatten,index,narrow,sigmoid,slice,split_with_sizes,sub,transpose,unbind,lift_fresh,fill_scalar_,fill_tensor_,to_copy,copy_from,max,sum,mm,mm_out,addmm,addmm_out,embedding,norm,norm_scalaropt_dim,true_divide,clamp_min,arange,zero_,reshape_and_cache_flash
    export VLLM_FL_PER_OP='rms_norm=flagos|vendor:musa|reference;rotary_embedding=flagos|vendor:musa|reference;silu_and_mul=flagos|vendor:musa|reference;mrope=flagos|vendor:musa|reference'

Install FlagGems (with ``copy_from`` and the MUSA ``mm``/``addmm`` changes),
FlagGems-vllm (with MUSA TLE D=128 attention, the combined-view stride KV
writer, and the KDA dispatch deduplication fix) and the FlagTree 3.6 TLE
runtime so that they are importable ahead of the vendor Triton package.

Usage:

    python examples/qwen3vl_embedding_offline_inference.py \
        --model /models/Qwen3-VL-Embedding-8B
"""

import argparse

import torch

from vllm import LLM
from vllm.config import AttentionConfig
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum

PROFILE = "qwen3vl-embedding-8b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-VL-Embedding-8B",
        help="Local model directory or Hugging Face model id.",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=32768,
        help="Maximum context length; long inputs raise the KV-cache footprint.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.85,
        help="Fraction of device memory the engine may reserve.",
    )
    parser.add_argument(
        "--disable-profile",
        action="store_true",
        help="Skip the platform-specific Qwen3-VL profile.",
    )
    return parser.parse_args()


def cosine_similarity(left, right) -> float:
    left = torch.tensor(left, dtype=torch.float64)
    right = torch.tensor(right, dtype=torch.float64)
    return torch.nn.functional.cosine_similarity(left, right, dim=0).item()


def main() -> None:
    args = parse_args()
    additional_config = {} if args.disable_profile else {"flagos_profile": PROFILE}

    llm = LLM(
        model=args.model,
        runner="pooling",
        convert="embed",
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=False,
        attention_config=AttentionConfig(backend=AttentionBackendEnum.FLASH_ATTN),
        additional_config=additional_config,
    )

    prompts = [
        "A cat sits on a warm windowsill.",
        "A kitten rests on a sunny ledge.",
        "Quarterly revenue grew by twelve percent.",
    ]
    outputs = llm.embed(prompts, use_tqdm=False)
    embeddings = [output.outputs.embedding for output in outputs]

    print(f"platform: {current_platform.device_type} ({current_platform.vendor_name})")
    print(f"profile: {additional_config.get('flagos_profile', 'none')}")
    print(f"embedding dim: {len(embeddings[0])}")
    print(f"similar pair cosine: {cosine_similarity(embeddings[0], embeddings[1]):.6f}")
    print(
        f"unrelated pair cosine: {cosine_similarity(embeddings[0], embeddings[2]):.6f}"
    )


if __name__ == "__main__":
    main()
