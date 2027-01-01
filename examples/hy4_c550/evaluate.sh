#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
out=${OUTPUT:?Set OUTPUT to a new results directory}
mkdir -m 700 -- "$out"
out=$(cd "$out" && pwd -P)
export BASE_URL=${BASE_URL:-http://127.0.0.1:8058}
echo "Results: $out"
extra=()
if [[ -n ${HF_CACHE:-} ]]; then
    [[ -d "$HF_CACHE/datasets" ]]
    extra=(--mount "type=bind,src=$HF_CACHE,dst=/root/.cache/huggingface,readonly")
fi
image=harbor.baai.ac.cn/flageval/flageval-llmeval@sha256:1396e5d63553530425db81ebf9a724aa98dc2e11aaf2e677c908f991a9cb7ce3
for t in math_500 gpqa_diamond_generative_cot; do
    docker run --rm --network host --mount type=bind,src="$out",dst=/results \
      "${extra[@]}" -e HF_DATASETS_OFFLINE=1 -e HF_HUB_OFFLINE=1 \
      -e HF_DATASETS_CACHE=/root/.cache/huggingface/datasets \
      -e LMEVAL_DATASET_DOWNLOAD_PATH=/app/lm_eval/tasks -e NO_PROXY='*' -e OPENAI_API_KEY=EMPTY \
      --entrypoint lm_eval "$image" --model openai-chat-completions --tasks "$t" \
      --model_args model=hy4-preview,base_url="${BASE_URL%/}"/v1/chat/completions,num_concurrent=2,timeout=21600 \
      --gen_kwargs temperature=0.9,top_p=1.0,top_k=-1,max_gen_toks=64000 \
      --apply_chat_template --log_samples --output_path "/results/$t"
done
python3 -B "$here/verify_scores.py" "$out"
