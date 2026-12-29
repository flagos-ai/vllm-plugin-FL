#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
export HY4_PROFILE=compact915-final PORT=${PORT:-8058} MASTER_PORT=${MASTER_PORT:-29658}
export MODEL_DIR=${MODEL_DIR:-/model}
if [[ ${1:-} != --dry-run && ${1:-} != --help ]]; then
    python -B "$here/check.py" --runtime --model "$MODEL_DIR"
fi
exec bash "$here/../hy4_c550_serve.sh" "$@"
