#!/bin/bash
# Copyright 2026 FlagOS Contributors
# Check T-Head PPU availability.
set -euo pipefail

echo "Current time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=== Checking T-Head PPU availability ==="

# nvidia-smi is a symlink to ppu-smi on T-Head PPU SDK
nvidia-smi

python - <<'PYCODE'
import torch

assert torch.cuda.is_available(), "T-Head accelerator is unavailable"
count = torch.cuda.device_count()
assert count >= 4, f"At least 4 T-Head devices are required, found {count}"

tensor = torch.ones((32, 32), device="cuda:0")
torch.cuda.synchronize()
print(f"T-Head devices: {count}")
print(f"Tensor smoke: {tensor.device} {tuple(tensor.shape)}")
PYCODE
