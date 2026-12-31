#!/bin/bash
# Copyright (c) 2026 BAAI. All rights reserved.
# Install the checked-out plugin into the Moore Threads MUSA CI image.
set -euo pipefail

git config --global --add safe.directory "$(pwd)"

python -m pip install --no-build-isolation --no-deps -e .
