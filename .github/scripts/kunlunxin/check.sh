#!/bin/bash
# Copyright (c) 2026 BAAI. All rights reserved.
# Check Kunlunxin P800 availability.
set -euo pipefail

if [[ -r /etc/bash_env.sh ]]; then
  # shellcheck disable=SC1091
  source /etc/bash_env.sh
fi
if [[ -x /flagos/bin/python ]]; then
  export PATH="/flagos/bin:${PATH}"
fi

echo "Current time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=== Checking Kunlunxin P800 availability ==="

: "${CUDA_VISIBLE_DEVICES:?CUDA_VISIBLE_DEVICES is not set}"

if command -v xpu-smi >/dev/null 2>&1; then
  xpu-smi || true
  echo "[device-check] hardware-identifiers:"
  if command -v timeout >/dev/null 2>&1; then
    timeout --kill-after=1s 5s xpu-smi -q -x \
      | grep -E '<(xpu id=|uuid>|serial>|sbl>|all_version>|cpld_version>)' \
      || echo "::warning::P800 identity query is unavailable."
  fi
else
  echo "::warning::xpu-smi not found; checking through torch.cuda."
fi

if python -u - <<'PY'
print("[device-check] torch-import: start", flush=True)
import torch
print("[device-check] torch-import: complete", flush=True)

if not torch.cuda.is_available():
    raise RuntimeError("Kunlunxin CUDA-compatible accelerator is unavailable")

count = torch.cuda.device_count()
print(f"Kunlunxin visible devices: {count}", flush=True)
if count < 4:
    raise RuntimeError(f"At least 4 visible Kunlunxin devices are required, found {count}")

print("[device-check] tensor-allocation: start", flush=True)
tensor = torch.ones((32, 32), device="cuda:0")
print("[device-check] tensor-allocation: complete", flush=True)
print("[device-check] cuda-synchronize: start", flush=True)
torch.cuda.synchronize()
print("[device-check] cuda-synchronize: complete", flush=True)
print(f"Tensor smoke: {tensor.device} {tuple(tensor.shape)}")
PY
then
  :
else
  status=$?
  echo "::error::P800 device check failed with exit code ${status}."
  if command -v timeout >/dev/null 2>&1 && command -v dmesg >/dev/null 2>&1; then
    echo "[device-check] recent GPU kernel messages:"
    timeout --kill-after=1s 5s dmesg -T 2>&1 | tail -n 300 \
      | grep -Ei 'xpu|noc|kl3|kunlun|not permitted|permission denied' || true
  fi
  exit "$status"
fi
