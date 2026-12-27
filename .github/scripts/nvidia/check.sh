#!/bin/bash
# Copyright (c) 2025 BAAI. All rights reserved.
# Check NVIDIA GPU availability.
set -euo pipefail

echo "Current time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=== Checking NVIDIA GPU availability ==="

nvidia-smi

if [[ "${FL_TEST_DEVICE:-}" == h20 ]]; then
    python3 - <<'PYTHON'
import torch

count = torch.cuda.device_count()
if count < 2:
    raise RuntimeError(f"Hopper TP2 tests require at least two devices, found {count}")
for index in range(count):
    capability = torch.cuda.get_device_capability(index)
    if capability != (9, 0):
        raise RuntimeError(f"Hopper tests require SM90, found {capability} on device {index}")
    print(f"Hopper device {index}: {torch.cuda.get_device_name(index)} SM90")
PYTHON
fi

# The official image supplies python3. Later shared workflow steps call python.
if ! command -v python >/dev/null && [[ -n "${GITHUB_PATH:-}" ]]; then
    bin=$(mktemp -d)
    ln -s "$(command -v python3)" "$bin/python"
    echo "$bin" >> "$GITHUB_PATH"
fi
