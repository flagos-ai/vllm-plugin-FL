#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
cd /work
export PATH=/opt/conda/bin:/flagos/bin:$PATH
export TRITON_CACHE_DIR=/work/triton TORCHINDUCTOR_CACHE_DIR=/work/inductor
export VLLM_CACHE_ROOT=/work/vllm-cache GEMS_CACHE_PATH=/work/gems
export FLAGGEMS_CACHE_DIR=/work/gems-code FLAGGEMS_DB_URL=sqlite:////work/gems.db
export E1_TRACE_DIR=/work/traces
report=/work/runtime.json
if [[ -n ${E1_SITE:-} ]]; then
    export PYTHONPATH="$E1_SITE${PYTHONPATH:+:$PYTHONPATH}"
    report="/work/runtime-$E1_PRESET.json"
elif [[ $E1_PRESET != native ]]; then
    # Compatibility with the original host-side container.sh launcher.
    extra=()
    if [[ -d /wheels ]]; then extra+=(--no-index --find-links /wheels); fi
    python3 -m pip install --no-cache-dir --disable-pip-version-check --no-deps \
        --target /work/deps --only-binary=:all: --require-hashes \
        "${extra[@]}" -r "$here/requirements.txt"
    export PYTHONPATH="/plugin:/work/deps${PYTHONPATH:+:$PYTHONPATH}"
fi
python3 -B "$here/preflight.py" | tee "$report"
exec bash "$here/launch.sh"
