#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export PATH=/opt/conda/bin:$PATH
if [[ $E1_PRESET != native ]]; then export PYTHONPATH="/plugin:/work/deps${PYTHONPATH:+:$PYTHONPATH}"; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_PROXY=127.0.0.1 no_proxy=127.0.0.1
export OPENBLAS_NUM_THREADS=5
exec python3 -B /example/evaluate.py "$@"
