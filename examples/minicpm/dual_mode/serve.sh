#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 4 || ! $1 =~ ^(0|[1-9][0-9]*)$ || ! $2 =~ ^(0|[1-9][0-9]*)$ || $1 == "$2" ]]; then
    echo "Usage: bash serve.sh GENERAL_GPU BATCH_GPU INTEGRATED_FLAGGEMS BATCH_SOURCE_DIR" >&2
    exit 2
fi

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
plugin=$(cd -- "$here/../../.." && pwd)
gems=$(cd -- "$3" && pwd)
batch=$(cd -- "$4" && pwd)
model=${MINICPM_MODEL_PATH:-/workspace/MiniCPM5-2B}
general_sparse=${FL_ILUVATAR_SPARSE_K8V4:-0}
general_utilization=${MINICPM_GENERAL_MEMORY_UTILIZATION:-0.74}
batch_utilization=${MINICPM_BATCH_MEMORY_UTILIZATION:-0.74}
port=${MINICPM_ROUTER_PORT:-9160}
if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || ((port > 65533)); then
    echo "MINICPM_ROUTER_PORT must be between 1 and 65533" >&2
    exit 2
fi
general_port=$((port + 1))
batch_port=$((port + 2))
if [[ $general_sparse != 0 && $general_sparse != 64 ]]; then
    echo "FL_ILUVATAR_SPARSE_K8V4 must be 0 or 64" >&2
    exit 2
fi
for dir in "$gems/src/flag_gems" "$plugin/vllm_fl" \
    "$batch/FlagGems/src/flag_gems" "$batch/vllm-plugin-FL/vllm_fl"; do
    if [[ ! -d "$dir" ]]; then
        echo "Missing source directory: $dir" >&2
        exit 2
    fi
done
python - "$port" "$general_port" "$batch_port" <<'PY'
import aiohttp
import socket
import sys

for port in map(int, sys.argv[1:]):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
PY

log_dir=$(mktemp -d "${MINICPM_LOG_ROOT:-${TMPDIR:-/tmp}}/minicpm-dual.XXXXXXXX")
echo "Logs: $log_dir"
pids=()
# Invoked by the EXIT trap below.
# shellcheck disable=SC2329
# Invoked by the EXIT trap; ShellCheck cannot infer this call.
# shellcheck disable=SC2317
cleanup() {
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

common=(--host 127.0.0.1 --served-model-name minicpm --max-model-len 131072
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' --no-enable-prefix-caching)
CUDA_VISIBLE_DEVICES="$1" VLLM_PLUGINS=fl FL_ILUVATAR_SPARSE_K8V4="$general_sparse" \
    PYTHONPATH="$gems/src:$plugin${PYTHONPATH:+:$PYTHONPATH}" \
    vllm serve "$model" "${common[@]}" --port "$general_port" --gpu-memory-utilization "$general_utilization" \
    >"$log_dir/general.log" 2>&1 &
pids+=("$!")
CUDA_VISIBLE_DEVICES="$2" VLLM_PLUGINS=fl FL_ILUVATAR_SPARSE_K8V4=0 FLAGOS_CARD_A_PROFILE=balanced \
    PYTHONPATH="$batch/FlagGems/src:$batch/vllm-plugin-FL${PYTHONPATH:+:$PYTHONPATH}" \
    vllm serve "$model" "${common[@]}" --port "$batch_port" --gpu-memory-utilization "$batch_utilization" \
    >"$log_dir/batch-827.log" 2>&1 &
pids+=("$!")
python "$here/router.py" --port "$port" --general "http://127.0.0.1:$general_port" \
    --batch "http://127.0.0.1:$batch_port" >"$log_dir/router.log" 2>&1 &
router_pid=$!
pids+=("$router_pid")

for ((attempt=0; attempt<240; attempt++)); do
    for pid in "${pids[@]}"; do
        kill -0 "$pid" || exit 1
    done
    if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1 &&
        curl -fsS --max-time 2 "http://127.0.0.1:$port/batch/health" >/dev/null 2>&1; then
        echo "Ready: http://127.0.0.1:$port/v1 and http://127.0.0.1:$port/batch/v1"
        wait "$router_pid"
        exit $?
    fi
    sleep 3
done
echo "Timed out waiting for both backends. See $log_dir" >&2
exit 1
