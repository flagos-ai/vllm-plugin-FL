#!/bin/bash
# Copyright (c) 2026 BAAI. All rights reserved.
# Install the checkout into the Kunlunxin CI Runtime.
set -euo pipefail

: "${GEMS_VENDOR:?GEMS_VENDOR is not set}"
: "${VLLM_PLUGINS:?VLLM_PLUGINS is not set}"

git config --global --add safe.directory "$PWD"

# The published CI image lacks the P800 sampling and grammar ops for Runner V2.
CI_FLAGGEMS_VLLM_VENDOR=kunlunxin python .github/scripts/install_flaggems_vllm.py --source-archive

# P800 tests use the Python operator schemas, which the CUDA extension suppresses.
VLLM_VENDOR="" python -m pip install --no-build-isolation --no-deps -e .
