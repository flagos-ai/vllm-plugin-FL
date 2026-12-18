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
# Preserve the image's FlagTree/Triton import path.
export PYTHONPATH="${PYTHONPATH:-/opt/triton}"

# MiniCPM W8A8/K8V4 requires the paired FlagGems kernels. The published image
# predates them. Pin the archive and its digest instead of following a PR ref.
# GitHub source archives lack SCM metadata; the local version identifies the
# pinned source, while pip's direct_url.json records the archive and SHA256.
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_FLAG_GEMS=5.5.0.dev0+g634d487 \
    python -m pip install --no-build-isolation --no-deps \
    -r requirements/iluvatar-optimizations.txt
python -m pip install --no-build-isolation --no-deps -e .
