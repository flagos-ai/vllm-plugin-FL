#!/bin/bash
# Copyright (c) 2025 BAAI. All rights reserved.
# Install the checked-out plugin into the MetaX CI image.
set -euo pipefail

git config --global --add safe.directory "$PWD"

SETUPTOOLS_SCM_PRETEND_VERSION_FOR_FLAG_GEMS=5.5.0.dev0+g634d487 \
    python -m pip install --no-build-isolation --no-deps \
    -r requirements/metax-optimizations.txt
python -m pip install --no-build-isolation --no-deps -e .
