#!/bin/bash
# Copyright (c) 2025 BAAI. All rights reserved.
# Check NVIDIA GPU availability.
set -euo pipefail

echo "Current time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=== Checking NVIDIA GPU availability ==="

nvidia-smi

# The official image supplies python3. Later shared workflow steps call python.
if ! command -v python >/dev/null && [[ -n "${GITHUB_PATH:-}" ]]; then
    bin=$(mktemp -d)
    ln -s "$(command -v python3)" "$bin/python"
    echo "$bin" >> "$GITHUB_PATH"
fi
