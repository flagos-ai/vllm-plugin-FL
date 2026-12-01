#!/bin/bash
# Copyright (c) 2025 BAAI. All rights reserved.
# Install the checked-out plugin into the Hygon CI image.
set -euo pipefail

git config --global --add safe.directory "$(pwd)"

# Keep --no-deps until #836 lands the pyproject.toml split.
pip install --no-build-isolation --no-deps -e .
