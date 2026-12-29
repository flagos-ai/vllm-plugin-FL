#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run inside the C550 base image after install.sh --all.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
# shellcheck source=examples/hy4_c550/runtime.sh
source "$here/runtime.sh"
export HY4_PROFILE=compact915-final PORT=${PORT:-8058} MASTER_PORT=${MASTER_PORT:-29658}
export MODEL_DIR=${MODEL_DIR:-/model}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
if [[ -n ${ROCE_HCA:-} ]]; then
    export NCCL_IB_HCA="$ROCE_HCA" MCCL_IB_HCA="$ROCE_HCA"
fi
if [[ -n ${GID_INDEX:-} ]]; then
    [[ $GID_INDEX =~ ^[0-9]+$ ]] || { echo "Expected a numeric GID_INDEX" >&2; exit 2; }
    export NCCL_IB_GID_INDEX="$GID_INDEX" MCCL_IB_GID_INDEX="$GID_INDEX"
fi
case ${1:-} in
    --help)
        echo "Set NODE_RANK=0|1, NODE_IP, MASTER_ADDR, SOCKET_IFNAME and ROCE_HCA on both nodes."
        echo "Optional: MODEL_DIR=/model PORT=8058 MASTER_PORT=29658 GID_INDEX STARTUP_TIMEOUT=1800"
        echo "launch.sh [--dry-run|--check]   --check waits for HTTP 200 and stops this stage."
        exit 0 ;;
    --dry-run) exec bash "$here/../hy4_c550_serve.sh" "$@" ;;
    --check|'') ;;
    *) echo "Usage: launch.sh [--dry-run|--check]" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || exit 2
export ROCE_HCA="${ROCE_HCA:-${MCCL_IB_HCA:-}}"
python -B "$here/check.py" --runtime --model "$MODEL_DIR"
if [[ ${1:-} == --check ]]; then
    export VLLM_LOGGING_LEVEL=INFO
    exec python -B "$here/startup.py" --check
fi
python -B "$here/startup.py"
exec bash "$here/../hy4_c550_serve.sh"
