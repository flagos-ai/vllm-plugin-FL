#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run in a fresh MetaX container after install.sh, with one C550 mapped as GPU 0.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
mode=${1:-serve}
case "$mode" in
    check|serve|profile) ;;
    *) echo "Usage: MODEL_PATH=/model bash $0 [check|serve|profile]" >&2; exit 2 ;;
esac
export PATH="/opt/conda/bin:$PATH" PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 VLLM_NO_USAGE_STATS=1
export GPU=0 MACA_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 PORT=${PORT:-18783}
export MODEL_PATH=${MODEL_PATH:-/model}
[[ "$MODEL_PATH" == /* && -d "$MODEL_PATH" ]] || { echo 'Set MODEL_PATH to an absolute checkpoint path' >&2; exit 1; }
[[ "$PORT" =~ ^[1-9][0-9]{0,4}$ && "$PORT" -le 65535 ]] || { echo 'Invalid PORT' >&2; exit 1; }
python - "$PORT" <<'PY'
import socket
import sys

with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", int(sys.argv[1])))

import torch
if torch.cuda.device_count() != 1 or "C550" not in torch.cuda.get_device_name(0):
    raise SystemExit("Map one available C550 as device 0")
PY

parent=${OUTPUT_DIR:-/work/runs}
mkdir -p "$parent"
work=$(mktemp -d "$(realpath "$parent")/$mode.XXXXXXXX")
mkdir "$work"/{results,traces}
echo "Run directory: $work"
export TRITON_CACHE_DIR="$work/triton" TORCHINDUCTOR_CACHE_DIR="$work/inductor"
export VLLM_CACHE_ROOT="$work/vllm-cache" GEMS_CACHE_PATH="$work/gems"
export FLAGGEMS_CACHE_DIR="$work/gems-code" FLAGGEMS_DB_URL="sqlite:///$work/gems.db"
args=(bash "$here/launch.sh")
if [[ $mode == profile ]]; then args+=(--trace-dir "$work/traces"); fi
cd "$work"
"${args[@]}" &
server=$!
# Invoked indirectly by the EXIT trap.
# shellcheck disable=SC2317,SC2329
cleanup() {
    kill -TERM "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
url="http://127.0.0.1:$PORT"
for ((i=0; i<360; i++)); do
    kill -0 "$server" 2>/dev/null || { echo 'Whisper terminated before readiness' >&2; exit 1; }
    if status=$(curl --noproxy '*' -s --max-time 3 -o /dev/null -w '%{http_code}' "$url/health") &&
        [[ $status == 200 ]] && kill -0 "$server" 2>/dev/null; then
        if [[ $mode == check ]]; then
            echo "HTTP 200 /health on port $PORT"
            exit 0
        fi
        echo "Ready at $url"
        wait "$server"
        exit 0
    fi
    sleep 5
done
echo 'Timed out waiting for Whisper' >&2
exit 1
