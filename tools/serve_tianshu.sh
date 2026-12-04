#!/usr/bin/env bash
set -euo pipefail
tianshu_source=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$tianshu_source"
test "$(command -v vllm)" = /usr/local/bin/vllm
test "$(TZ=Asia/Shanghai date +%H)" -ge 6
tianshu_stop_at=$(TZ=Asia/Shanghai date -d "$(TZ=Asia/Shanghai date +%F) 23:58:00" +%s)
tianshu_remaining=$((tianshu_stop_at-$(date +%s)))
test "$tianshu_remaining" -gt 0
ixsmi | grep -q 'No running processes found'
python3 - <<'PY'
import socket
with socket.socket() as s:
    s.bind(('0.0.0.0',9031))
PY
unset VLLM_SERVER_DEV_MODE
export VLLM_PLUGINS=fl
export VLLM_FL_TIANSHU_SOURCE_ROOT="$tianshu_source"
export VLLM_FL_TIANSHU_GEMS_SOURCE_ROOT="$(dirname -- "$tianshu_source")/FlagGems"
exec timeout --signal=TERM --kill-after=10 "$tianshu_remaining" \
 /usr/local/bin/vllm serve /workspace/MiniCPM5-2B \
 --port 9031 --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
 --served-model-name minicpm --gpu-memory-utilization 0.85 --max-model-len 131072
