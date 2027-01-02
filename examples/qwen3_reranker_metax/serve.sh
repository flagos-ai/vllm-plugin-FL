#!/usr/bin/env bash
# Copyright (c) 2026 BAAI. All rights reserved.
set -euo pipefail

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo "Usage: $0 MODEL_DIRECTORY [PORT]"
  exit 0
fi
if (( $# < 1 || $# > 2 )) || [[ ! -f "$1/config.json" ]]; then
  echo "Expected a local Qwen3-Reranker-8B directory containing config.json." >&2
  exit 2
fi
port=${2-8000}
if [[ ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
  echo "Expected a port between 1 and 65535." >&2
  exit 2
fi
example_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model_dir=$(cd -- "$1" && pwd)
overrides='{"architectures":["Qwen3ForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}'

# Keep the C550 BF16 mm_out exception local to this model. Preserve both
# masked_fill exclusions from the MetaX profile in the replacement list.
exec env -u GEMS_VENDOR -u VLLM_FL_FLAGOS_WHITELIST -u VLLM_FL_FLAGOS_BLACKLIST_APPEND \
  VLLM_PLUGINS=fl USE_FLAGGEMS=1 FLAGGEMS_VENDOR=metax \
  VLLM_FL_FLAGOS_BLACKLIST=mm_out,masked_fill,masked_fill_ \
  vllm serve "$model_dir" --served-model-name Qwen3-Reranker-8B \
    --host 127.0.0.1 --port "$port" --runner pooling \
    --dtype bfloat16 --tensor-parallel-size 1 \
    --max-model-len 32768 --max-num-seqs 512 --seed 0 \
    --hf-overrides "$overrides" --no-enable-prefix-caching \
    --chat-template "$example_dir/reranker.jinja" --max-num-batched-tokens 2048
