#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

# Run the BF16 checkpoint with the Ascend FL runtime for vLLM 0.32.
# Install the public FlagAttention provider in the activated Ascend environment:
#   python -m pip install --no-deps "flag_attn @ git+https://github.com/FlagOpen/FlagAttention.git@2f23f44b32db4aaeb55a493dbc4be08ce42d2613"
# Use FlagTree 0.7.2+ascend3.5 with its TLE/MLIR bindings and CANN SHMEM 1.6.0.
# Set up the V2 sampler with .github/scripts/install_ascend_flaggems_vllm.py.
# This example uses 16 visible NPU devices and serves the text path.

set -euo pipefail

if [[ $# != 1 ]]; then
    echo "Usage: $0 <MiniMax-M3 BF16 checkpoint path>" >&2
    exit 2
fi

export VLLM_PLUGINS=fl
export VLLM_FL_PLATFORM=ascend
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1200}"
export USE_FLAGGEMS=0

exec vllm serve "$1" \
    --host 127.0.0.1 \
    --served-model-name minimax-m3 \
    --safetensors-load-strategy prefetch \
    --trust-remote-code \
    --dtype bfloat16 \
    --tensor-parallel-size 8 \
    --data-parallel-size 2 \
    --enable-expert-parallel \
    --all2all-backend allgather_reducescatter \
    --distributed-executor-backend mp \
    --block-size 128 \
    --max-model-len 2048 \
    --max-num-seqs 2 \
    --max-num-batched-tokens 2048 \
    --gpu-memory-utilization 0.92 \
    --reasoning-parser minimax_m3 \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --enable-chunked-prefill \
    --enable-prefix-caching \
    --enforce-eager
