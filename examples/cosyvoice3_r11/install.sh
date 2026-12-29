#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
# Install from public source archives and distribution files prepared by fetch.py.
set -euo pipefail
: "${CV3_ENV:?Use a fresh environment path}"
: "${1:?Supply the directory prepared by fetch.py}"
repo=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$repo"
python3 -m venv --system-site-packages "$CV3_ENV/venv"
export PATH="$CV3_ENV/venv/bin:$PATH" PYTHONNOUSERSITE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INDEX=1 PIP_NO_CACHE_DIR=1
install=(python -m pip install --no-deps --no-build-isolation --find-links "$1/downloads")
"${install[@]}" -r requirements/cosyvoice3-public.txt
"${install[@]}" -r requirements/cosyvoice3-metax.txt
# codeload archives do not carry Git metadata. The commit in fetch.py pins
# the source used to generate the archived setuptools-scm version.
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_FLAG_GEMS=5.5.0.dev0+gc2b27429b \
    "${install[@]}" --ignore-installed -e "$1/FlagGems"
"${install[@]}" --ignore-installed -e "$1/FlagGems-vllm"
"${install[@]}" --ignore-installed "$1"/downloads/mcoplib-*.whl
"${install[@]}" --ignore-installed "$1"/wheels/flagtree-*.whl
"${install[@]}" -e .
source_dir="$CV3_ENV/CosyVoice"
export PYTHONPATH="$repo/examples:$repo:$source_dir:$source_dir/third_party/Matcha-TTS${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
python -B - <<'CHECK'
import os
from pathlib import Path

from cosyvoice3_c550_prepare import check_environment

check_environment(Path(os.environ["CV3_ENV"]) / "CosyVoice")

# Resolve transitive dependencies of the engine and the acoustic model.
# This is an offline import check, without a GPU device or any weights.
import xgrammar
import cosyvoice.flow.flow_matching
from cosyvoice.cli.cosyvoice import AutoModel
CHECK
