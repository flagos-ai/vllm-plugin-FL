# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""NVIDIA BF16 inference compatibility for FlagGems-vllm 0.3.0.dev1."""

import triton
import triton.language as tl
from flaggems_vllm.utils import pointwise_dynamic


# https://github.com/flagos-ai/FlagGems-vllm/issues/2196
@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def silu_and_mul_bf16(gate, up):
    x = gate.to(tl.float32)
    silu = tl.fdiv(x, 1.0 + tl.exp(-x))
    # vLLM's CUDA kernel rounds the activation before multiplication.
    # Rounding only the product changes Qwen4 FP8 MTP token selection.
    return silu.to(tl.bfloat16).to(tl.float32) * up.to(tl.float32)
