#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
# Invoked only in the isolated vendor image, never in the plugin container.
set -euo pipefail
unset VLLM_PLUGINS VLLM_FL_FLAGOS_WHITELIST VLLM_FL_FLAGOS_BLACKLIST VLLM_FL_FLAGOS_BLACKLIST_APPEND
export PATH="/opt/conda/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export USE_FLAGGEMS=0 HF_HUB_OFFLINE=1 COSYVOICE_ROOT=/inputs/CosyVoice
python -m venv --system-site-packages /opt/native
export PATH="/opt/native/bin:$PATH"
python -m pip install --no-build-isolation --no-deps --find-links /inputs/downloads Cython==3.1.4
python -m pip install --no-build-isolation --no-deps --find-links /inputs/downloads -r requirements/cosyvoice3-metax.txt
export PYTHONPATH="$COSYVOICE_ROOT:$COSYVOICE_ROOT/third_party/Matcha-TTS${PYTHONPATH:+:$PYTHONPATH}"
exec python -Bu examples/cosyvoice3_r11/native.py
