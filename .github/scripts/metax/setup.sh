#!/bin/bash
# Copyright (c) 2025 BAAI. All rights reserved.
# Install the checked-out plugin into the MetaX CI image.
set -euo pipefail

git config --global --add safe.directory "$PWD"

python -m pip install --no-build-isolation \
    --constraint /opt/metax-stack/native-overrides.txt -e ".[test]"
