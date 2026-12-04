#!/bin/bash
# Copyright (c) 2025 BAAI. All rights reserved.
# Install the checked-out plugin into the published Iluvatar CI image.
set -euo pipefail

: "${GEMS_VENDOR:?GEMS_VENDOR is not set}"
: "${VLLM_PLUGINS:?VLLM_PLUGINS is not set}"

git config --global --add safe.directory "$(pwd)"

# FlagGems-vllm is supplied by the CI image. Never replace it during setup;
# missing packages indicate a broken image, not a request to install from Git.
python -c 'from importlib.metadata import version; print("Reusing image FlagGems-vllm", version("flaggems-vllm"))'
export PYTHONPATH=/opt/triton
pip install --no-build-isolation --no-deps -e .
