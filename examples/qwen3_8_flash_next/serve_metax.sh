#!/bin/sh
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Validated MetaX C550 vLLM0.32 profile.
set -eu
: "${MODEL_PATH:?Set MODEL_PATH to the model directory}"
: "${QWEN38_CACHE_ROOT:?Set QWEN38_CACHE_ROOT to a service-specific cache directory}"
if [ "${MTP:-off}" != off ]; then
    printf '%s\n' 'This vLLM0.32 profile supports MTP off only.' >&2
    exit 2
fi
SCRIPT_DIR=$(CDPATH="" cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH="" cd -- "$SCRIPT_DIR/../.." && pwd)
mkdir -p -- "$QWEN38_CACHE_ROOT"
CACHE_DIR=$(CDPATH="" cd -- "$QWEN38_CACHE_ROOT" && pwd)
export GEMS_VENDOR=metax VLLM_PLUGINS=fl USE_FLAGTUNE=0
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
export FLAGGEMS_CACHE_DIR="$CACHE_DIR/fg-code" TORCHINDUCTOR_CACHE_DIR="$CACHE_DIR/inductor"
export VLLM_CACHE_ROOT="$CACHE_DIR/vllm" TMPDIR="$CACHE_DIR/tmp"
mkdir -p "$TMPDIR" "$CACHE_DIR/triton"
if [ -d /opt/qwen38/profile/triton ]; then
    cp -rn /opt/qwen38/profile/triton/. "$CACHE_DIR/triton/"
fi
if [ ! -f "$CACHE_DIR/gems.db" ] && [ -f /opt/qwen38/profile/selected-gems.db ]; then
    cp /opt/qwen38/profile/selected-gems.db "$CACHE_DIR/gems.db"
fi
export USE_FLAGGEMS=1 VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_FL_PREFER_ENABLED=1 VLLM_FL_PREFER=flagos VLLM_FL_OOT_ENABLED=1
export VLLM_FL_CONFIG="$REPO_ROOT/vllm_fl/dispatch/config/qwen3_8_flash_next_metax.yaml"
export VLLM_TUNED_CONFIG_FOLDER="$SCRIPT_DIR/metax_tuning/moe-configs"
export VLLM_MOE_SKIP_PADDING=0 VLLM_DISABLE_SHARED_EXPERTS_STREAM=1
export FLAGGEMS_METAX_TLE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
export TRITON_CACHE_DIR="$CACHE_DIR/triton" GEMS_CACHE_PATH="$CACHE_DIR/gems"
export FLAGGEMS_DB_URL="${FLAGGEMS_DB_URL:-sqlite:///$CACHE_DIR/gems.db}"
export FLAGGEMS_ENABLE_OPLIST_PATH="$CACHE_DIR/enabled-ops.txt"
unset FLAGCX_PATH FLAGGEMS_FORCE_TLE VLLM_FL_USE_FLAGGEMS_VLLM
exec "${VLLM_BIN:-vllm}" serve "$MODEL_PATH" --config "$SCRIPT_DIR/metax.yaml" --no-enable-prefix-caching "$@"
