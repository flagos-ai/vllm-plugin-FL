#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd /work
export PATH=/opt/conda/bin:$PATH
export TRITON_CACHE_DIR=/work/triton TORCHINDUCTOR_CACHE_DIR=/work/inductor
export VLLM_CACHE_ROOT=/work/vllm-cache GEMS_CACHE_PATH=/work/gems
export FLAGGEMS_CACHE_DIR=/work/gems-code FLAGGEMS_DB_URL=sqlite:////work/gems.db
export E1_TRACE_DIR=/work/traces
if [[ $E1_PRESET == native ]]; then
    python3 -B /example/preflight.py | tee /work/runtime.json
    exec bash /example/launch.sh
fi
extra=()
if [[ -d /wheels ]]; then extra+=(--no-index --find-links /wheels); fi
python3 -m pip install --no-cache-dir --disable-pip-version-check --no-deps \
    --target /work/deps --only-binary=:all: --require-hashes \
    "${extra[@]}" -r /example/requirements.txt
export PYTHONPATH="/plugin:/work/deps${PYTHONPATH:+:$PYTHONPATH}"
python3 -B /example/preflight.py | tee /work/runtime.json
exec bash /example/launch.sh
