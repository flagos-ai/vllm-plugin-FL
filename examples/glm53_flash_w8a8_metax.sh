#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
set -euo pipefail

model_dir=${1:?Usage: glm53_flash_w8a8_metax.sh CHECKPOINT_DIR}
export GEMS_VENDOR=metax
export VLLM_PLUGINS=fl
# Use the native mm for repeatable FP32 mHC projections and native bmm.out
# for the K=4 residual reduction on the MACA 3.8.1.3 release.
export VLLM_FL_FLAGOS_BLACKLIST_APPEND="${VLLM_FL_FLAGOS_BLACKLIST_APPEND:+${VLLM_FL_FLAGOS_BLACKLIST_APPEND},}bmm_out,mm"

exec vllm serve "$model_dir" \
    --served-model-name glm53 --host 127.0.0.1 --port 18853 \
    --tensor-parallel-size 8 --disable-custom-all-reduce \
    --speculative-config '{"method":"mtp","num_speculative_tokens":1}' \
    --max-model-len 2048 --max-num-batched-tokens 512 --max-num-seqs 2 \
    --limit-mm-per-prompt '{"image":{"count":1,"width":224,"height":224},"video":0}' \
    --no-enable-prefix-caching --enforce-eager
