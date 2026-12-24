#!/bin/bash
# Copyright (c) 2025 BAAI. All rights reserved.
# Setup script for CUDA CI environment.
set -euo pipefail

git config --global --add safe.directory "$(pwd)"

uv pip install --system --break-system-packages --upgrade pip

# Existing CI images may contain an older FlagGems release.
if ! python3 .github/scripts/nvidia/check_flaggems.py; then
    uv pip install --system --break-system-packages --no-build-isolation --no-deps \
        "flag-gems @ git+https://github.com/flagos-ai/FlagGems.git@v5.4.0"
fi

uv pip install --system --break-system-packages --no-build-isolation -e ".[test]"

python3 .github/scripts/install_flaggems_vllm.py

python3 .github/scripts/nvidia/check_flaggems.py

# TEMPORARY: some DSW H20 runners expose only ~64MB /dev/shm even when the
# container requests host IPC. Remount a private 32GiB tmpfs inside this job
# container when available space is low. Remove after the runner-side fix.
shm_avail_kb=$(df -k --output=avail /dev/shm | tail -1 | tr -d ' ')
if [ "${shm_avail_kb:-0}" -lt 1048576 ] 2>/dev/null; then
    mount -t tmpfs -o size=32g,mode=1777 tmpfs /dev/shm
    echo "remounted /dev/shm at 32g (inherited available was ${shm_avail_kb}KB)"
    df -h /dev/shm | tail -1
fi
