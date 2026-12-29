#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
# Usage: MODEL_DIR=/path/to/weights bash prepare_inputs.sh /absolute/new/input-folder
# Uses only the tokenizer file from the authorized checkpoint. Both container
# phases are offline, CPU-only, and produce local private request fixtures.
set -euo pipefail
umask 077
input=${1:?Supply a new absolute path for private evaluation inputs}
: "${MODEL_DIR:?Set MODEL_DIR to the W8A8 model directory}"
tools=$(cd "$(dirname "$0")" && pwd -P)
flags=${FLAGEVAL_IMAGE:-harbor.baai.ac.cn/flageval/flageval-llmeval@sha256:1396e5d63553530425db81ebf9a724aa98dc2e11aaf2e677c908f991a9cb7ce3}
model=${K7B_IMAGE:-fl-deepseek-v4-pro:k7b}
[[ $input = /* && $MODEL_DIR = /* && -r $MODEL_DIR/tokenizer.json ]]
[[ $input != *,* && $tools != *,* && $MODEL_DIR != *,* ]]
docker image inspect "$flags" >/dev/null 2>&1 || docker pull "$flags"
docker image inspect "$model" >/dev/null
mkdir -m 700 -- "$input"
common=(--rm --network none --pull never --entrypoint python
        --mount "type=bind,src=$tools,dst=/tools,readonly"
        --mount "type=bind,src=$input,dst=/inputs")
for task in math_500 gpqa_diamond_generative_cot; do
    docker run "${common[@]}" -e "DSV4_INPUT_UID=$(id -u)" -e "DSV4_INPUT_GID=$(id -g)" \
        "$flags" -B /tools/prepare_inputs.py --task "$task" --out /inputs
done
docker run "${common[@]}" --user "$(id -u):$(id -g)" \
    --mount "type=bind,src=$MODEL_DIR/tokenizer.json,dst=/tokenizer.json,readonly" \
    "$model" -B /tools/prepare_inputs.py --tokenizer /tokenizer.json --out /inputs
docker run "${common[@]}" --user "$(id -u):$(id -g)" "$model" -B /tools/accuracy.py verify --inputs /inputs
