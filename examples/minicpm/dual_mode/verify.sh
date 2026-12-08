#!/usr/bin/env bash
set -euo pipefail

model=${MINICPM_MODEL_PATH:-/workspace/MiniCPM5-2B}
port=${MINICPM_ROUTER_PORT:-9160}
out=$(mktemp -d "${MINICPM_LOG_ROOT:-${TMPDIR:-/tmp}}/minicpm-verify.XXXXXXXX")
echo "Results: $out"

for route in /health /batch/health; do
    curl -fsS --max-time 10 "http://127.0.0.1:$port$route" >/dev/null
done
for prefix in '' /batch; do
    mode=general
    if [[ -n $prefix ]]; then mode=batch-827; fi
    for stream in false true; do
        curl -fsS --max-time 180 -D "$out/$mode-$stream.headers" \
            -H 'Content-Type: application/json' \
            -d '{"model":"minicpm","messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":24,"temperature":0,"stream":'"$stream"'}' \
            "http://127.0.0.1:$port$prefix/v1/chat/completions" >"$out/$mode-$stream.body"
        grep -iq "^X-MiniCPM-Mode: $mode" "$out/$mode-$stream.headers"
    done
    grep -q '^data: \[DONE\]' "$out/$mode-true.body"
    python -c 'import json, sys; assert json.load(sys.stdin)["choices"][0]["message"]' <"$out/$mode-false.body"
done

for entry in "general:$((port + 1))" "batch-827:$((port + 2))"; do
    curl -fsS "http://127.0.0.1:${entry#*:}/metrics" >"$out/${entry%:*}-before.txt"
done

bench() {
    local name=$1 endpoint=$2 input=$3 output=$4 concurrent=$5 count=$6 range=$7
    vllm bench serve --backend vllm --model minicpm --tokenizer "$model" \
        --host 127.0.0.1 --port "$port" --endpoint "$endpoint" --dataset-name random --ignore-eos \
        --random-input-len "$input" --random-output-len "$output" --random-range-ratio "$range" \
        --max-concurrency "$concurrent" --num-prompts "$count" --seed 42 >"$out/$name.log" 2>&1
    awk -v count="$count" '
        /^Successful requests:/ { delivered = $NF }
        /^Failed requests:/ { failed = $NF }
        END { exit !(delivered == count && failed == 0) }
    ' "$out/$name.log"
}

bench general-mixed /v1/completions 17408 512 32 64 '{"input":0.88,"output":0}' &
general_pid=$!
(
    bench batch-16k /batch/v1/completions 16384 1024 64 128 0
    bench batch-32k /batch/v1/completions 32768 512 32 32 0
) &
batch_pid=$!
status=0
wait "$general_pid" || status=1
wait "$batch_pid" || status=1
if [[ $status != 0 ]]; then exit "$status"; fi

bench general-16k /v1/completions 16384 1024 64 128 0
bench general-32k /v1/completions 32768 512 32 32 0

for entry in "general:$((port + 1))" "batch-827:$((port + 2))"; do
    curl -fsS "http://127.0.0.1:${entry#*:}/metrics" >"$out/${entry%:*}-after.txt"
done

touch "$out/complete"
