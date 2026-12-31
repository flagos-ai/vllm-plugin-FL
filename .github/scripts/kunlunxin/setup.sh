#!/bin/bash
# Copyright (c) 2026 BAAI. All rights reserved.
# Install the checked-out plugin into the Kunlunxin CI image.
set -euo pipefail

git config --global --add safe.directory "$PWD"

python -m pip install --no-build-isolation --no-deps -e .
