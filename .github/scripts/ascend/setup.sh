#!/bin/bash
# Copyright (c) 2026 BAAI. All rights reserved.
# Use the dependency image built by docker/ascend/Dockerfile.
set -euo pipefail

git config --global --add safe.directory "$(pwd)"

# Keep --no-deps until #836 lands the pyproject.toml split.
pip install --no-build-isolation --no-deps -e .

# Runner V2 sampling requires flaggems_vllm.v2_apply_penalties, not yet in the daily wheel (#703).
python .github/scripts/install_ascend_flaggems_vllm.py
