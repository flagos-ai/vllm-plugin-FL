#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Source this in the public C550 base image, from any checkout location.
hy4_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
export PATH="/opt/conda/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export FLAGCX_PATH=/opt/hy4-flagcx
export PYTHONPATH="$hy4_root:/opt/hy4-operators/src:$FLAGCX_PATH/src"
export LD_LIBRARY_PATH="$FLAGCX_PATH/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME=/tmp/hy4-cache TRITON_CACHE_DIR=/tmp/hy4-cache/triton
export VLLM_CACHE_ROOT=/tmp/hy4-cache/vllm TORCHINDUCTOR_CACHE_DIR=/tmp/hy4-cache/inductor
export VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 GEMS_VENDOR=metax
unset VLLM_VENDOR
