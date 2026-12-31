#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Separate mid-profile benchmark. Requires authorized offline FlagEval datasets.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
image=harbor.baai.ac.cn/flageval/flageval-llmeval@sha256:1396e5d63553530425db81ebf9a724aa98dc2e11aaf2e677c908f991a9cb7ce3
case "${1:-}" in prepare|run) ;; *) echo 'Use evaluate.sh prepare|run on a fresh directory.' >&2; exit 2 ;; esac
[[ ${PROFILE:?} == mid && ${ROLE:?} == p0 ]]
: "${P0_IP:?}" "${D0_IP:?}" "${EVAL_DIR:?}"
mkdir -m 700 -- "$EVAL_DIR"
EVAL_DIR=$(cd "$EVAL_DIR" && pwd -P)
EVAL_SESSION=$(python3 -c 'import uuid;print(uuid.uuid4().hex)')
export EVAL_ENDPOINT="http://$P0_IP:9840/v1/chat/completions"
export P0_IP D0_IP EVAL_DIR EVAL_SESSION
printf '%s\n' "$EVAL_SESSION" > "$EVAL_DIR/session"
offline() {
    docker run --rm --network none --cpus=4 --memory=16g --security-opt=no-new-privileges \
        --mount "type=bind,src=$here,dst=/glm,readonly" \
        --mount "type=bind,src=$EVAL_DIR,dst=/work" \
        -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e EVAL_SESSION -e EVAL_ENDPOINT \
        --entrypoint python "$image" -Bu /glm/score.py "$1" "$2" \
        > "$EVAL_DIR/$2-$1.log" 2>&1
}
tasks=(gpqa_diamond_generative_cot math_500)
mkdir -m 700 -- "$EVAL_DIR/requests"
for task in "${tasks[@]}"; do
    mkdir -m 700 -- "$EVAL_DIR/requests/$task"
    offline prepare "$task"
    tail -1 "$EVAL_DIR/$task-prepare.log"
done
# Reopen the exact request set as the host caller before contacting the engines.
python3 -B - "$here" <<'CHECK_REQUESTS'
import sys

sys.path.insert(0, sys.argv[1])
from generate import load_requests

print(f"Verified {len(load_requests())} requests as the host user")
CHECK_REQUESTS
[[ $1 == run ]] || exit 0
python3 -Bu "$here/generate.py"
status=0
for task in "${tasks[@]}"; do
    offline score "$task" || status=1
    tail -2 "$EVAL_DIR/$task-score.log"
done
exit "$status"
