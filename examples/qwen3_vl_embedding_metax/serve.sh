#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Container-local service. Only the checkpoint and optional output need mounts.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
export PATH=/opt/conda/bin:/flagos/bin:$PATH
export E1_PRESET=${1:-archive} GPU=${GPU:-0} PORT=${PORT:-18971}
unset VLLM_FL_QWEN3_SLOT_DIR
if [[ $E1_PRESET == coverage ]]; then
    export E1_PRESET=archive VLLM_FL_QWEN3_SLOT_DIR=/work/slot-mapping
fi
if (( $# > 1 )) || [[ $E1_PRESET != archive && $E1_PRESET != retrieval ]]; then
    echo "Usage: bash serve.sh [archive|coverage|retrieval]" >&2; exit 2
fi
[[ $GPU =~ ^[0-9]$ && $PORT =~ ^[1-9][0-9]{0,4}$ && $PORT -le 65535 ]] || {
    echo "Expected one GPU index and a valid TCP port" >&2; exit 2
}
E1_SITE=$(cd "$here/../.." && pwd -P)/.qwen-e1
if [[ ! -f $E1_SITE/vllm_fl/__init__.py ]]; then
    echo "Run bash $here/install.sh first" >&2; exit 2
fi
export E1_SITE MODEL_DIR=/model MACA_VISIBLE_DEVICES="$GPU" CUDA_VISIBLE_DEVICES="$GPU"
export GEMS_VENDOR=metax VLLM_PLUGINS=fl USE_FLAGGEMS=1 USE_FLAGTUNE=0
export VLLM_NO_USAGE_STATS=1 VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 VLLM_USE_V2_MODEL_RUNNER=0
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
python3 - "$PORT" <<'PY'
import socket
import sys
with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", int(sys.argv[1])))
PY
python3 "$here/prepare.py" model "$MODEL_DIR" --check-only
if [[ $E1_PRESET == retrieval ]]; then
    python3 "$here/prepare.py" retrieval /mteb --check-only
fi
mkdir -p /work/{results,traces}
exec bash "$here/entrypoint.sh"
