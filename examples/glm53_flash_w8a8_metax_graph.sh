#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
set -euo pipefail

model_dir=${1:?Usage: glm53_flash_w8a8_metax_graph.sh CHECKPOINT_DIR [VLLM_ARGS...]}
shift
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export VLLM_FL_CONFIG="${VLLM_FL_CONFIG:-$script_dir/glm53_flash_w8a8_metax.yaml}"
export GEMS_VENDOR=metax
export VLLM_PLUGINS=fl
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export FLAG_GEMS_W8A8_QUANT_FUSION=${FLAG_GEMS_W8A8_QUANT_FUSION:-quant_oai}
# FG bmm.out cannot handle K=4. Native mm keeps the FP32 mHC reduction stable.
# Native index_select and index_copy_ preserve strided and mixed KDA state.
# Native linear, scalar fills and views avoid eager dispatch and tuning costs.
# FGV paged_mqa_logits handles physical pages without the generic FP8 dot.
export VLLM_FL_FLAGOS_BLACKLIST_APPEND="${VLLM_FL_FLAGOS_BLACKLIST_APPEND:+${VLLM_FL_FLAGOS_BLACKLIST_APPEND},}bmm_out,mm,index_select,index_copy_,fp8_fp4_paged_mqa_logits,full,fill_scalar_,linear,slice,transpose"

exec vllm serve "$model_dir" \
    --served-model-name glm53 --host 127.0.0.1 --port 18853 \
    --tensor-parallel-size 8 --disable-custom-all-reduce \
    --speculative-config '{"method":"mtp","num_speculative_tokens":1}' \
    --max-model-len 17408 --max-num-seqs 64 --max-num-batched-tokens 4096 \
    --kv-cache-memory-bytes 18522046464 \
    --limit-mm-per-prompt '{"image":{"count":1,"width":224,"height":224},"video":0}' \
    --no-enable-prefix-caching --async-scheduling --cudagraph-metrics \
    --kernel-config '{"enable_jit_warmup":false}' \
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2,4,8,16,32,64,96,128],"cudagraph_mm_encoder":false}' \
    "$@"
