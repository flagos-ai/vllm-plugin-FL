#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
export PATH=/opt/conda/bin:/flagos/bin:$PATH
if [[ -d "$here/../../.qwen-e1" ]]; then
    cd /work
    site=$(cd "$here/../.." && pwd -P)
    export PYTHONPATH="$site/.qwen-e1${PYTHONPATH:+:$PYTHONPATH}"
    export PORT=${PORT:-18971} E1_PRESET=archive
    if [[ ${1:-} == retrieval ]]; then export E1_PRESET=retrieval; fi
elif [[ ${E1_PRESET:-} != native ]]; then
    export PYTHONPATH="/plugin:/work/deps${PYTHONPATH:+:$PYTHONPATH}"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_PROXY=127.0.0.1 no_proxy=127.0.0.1
export OPENBLAS_NUM_THREADS=5
if [[ ${1:-} == prepare ]]; then
    shift
    exec python3 -B "$here/prepare_service.py" "$@"
fi
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Optional preparation: evaluate.sh prepare [--lengths 1024 4096 16384]'
fi
exec python3 -B "$here/evaluate.py" "$@"
