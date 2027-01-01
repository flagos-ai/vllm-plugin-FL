#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Host-side wrappers. Only explicit bench, capture and accuracy actions send requests.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
base=${BASE_URL:-http://127.0.0.1:${PORT:-8058}}
export BASE_URL=${base%/}
case "${1:---help}" in
    --help)
        cat <<'USAGE'
On the PP0 server, run this file with one action at a time.
No inference:
  client.sh prompt TOKENIZER.json       Verify the fixed 4096-token prompt.
  client.sh verify-window RESULTS_DIR   Recheck both capture phases offline.
  client.sh plan                        Display the exact client command lines.
  client.sh new REVIEW.csv              Create an unfilled rank-0 review.
  client.sh check REVIEW.csv            Validate a completed review.
Requires an already running service:
  MODEL_PATH=/absolute/checkpoint client.sh bench NEW_DIR
  client.sh capture NEW_DIR             Set HY4_TRACE_DIR (container) or TRACE_DIR (host) for PP0.
  client.sh accuracy NEW_DIR            Uses the pinned offline FlagEval image.
Use the same IMAGE and PORT as the serving container, or specify BASE_URL.
USAGE
        ;;
    new|check)
        [[ $# == 2 ]] || exit 2
        exec python3 -B "$here/review.py" "$1" "$2"
        ;;
    plan)
        [[ $# == 1 ]] || exit 2
        exec python3 -B "$here/benchmark.py" --dry-run --output /results/run
        ;;
    prompt|verify-window)
        [[ $# == 2 ]] || exit 2
        exec python3 -B "$here/capture.py" "$1" "$2"
        ;;
    capture)
        [[ $# == 2 ]] || exit 2
        exec python3 -B "$here/capture.py" "$BASE_URL" "$2"
        ;;
    accuracy)
        [[ $# == 2 ]] || exit 2
        export OUTPUT=$2
        exec bash "$here/evaluate.sh"
        ;;
    bench)
        [[ $# == 2 ]] || exit 2
        : "${MODEL_PATH:?Set the HY4 checkpoint path}"
        [[ $MODEL_PATH == /* && -s $MODEL_PATH/tokenizer.json && $MODEL_PATH != *,* ]]
        mkdir -m 700 -- "$2"
        out=$(cd "$2" && pwd -P)
        [[ $out != *,* ]]
        exec docker run --rm --network host \
            --mount "type=bind,src=$MODEL_PATH,dst=/model,readonly" \
            --mount "type=bind,src=$out,dst=/results" \
            -e BASE_URL -e VLLM_PLUGINS= -e HF_HUB_OFFLINE=1 \
            --entrypoint /opt/conda/bin/python "${IMAGE:-hy4-final}" \
            -B /opt/hy4-plugin/examples/hy4_c550/benchmark.py --output /results/run
        ;;
    *) echo "Unknown action: $1" >&2; exit 2;;
esac
