#!/bin/bash
# Copyright (c) 2025 BAAI. All rights reserved.
# Install this checkout without changing the image's native vLLM CUDA/FL runtime.
set -euo pipefail

export PIP_BREAK_SYSTEM_PACKAGES=1
if [[ ! -d /opt/fl-runtime ]]; then
    # CI can run directly on the official image or use the prebuilt ci stage.
    apt-get update
    apt-get install -y --no-install-recommends git curl zlib1g-dev libxml2-dev
    wheels=$(mktemp -d)
    bash docker/cuda/build-wheels.sh "$wheels"
    bash docker/cuda/install-runtime.sh "$wheels"
fi
git config --global --add safe.directory "$(pwd)"

export PYTHONPATH="/opt/fl-runtime${PYTHONPATH:+:$PYTHONPATH}"
export FLAGCX_PATH=/opt/fl-runtime/flagcx
export LD_LIBRARY_PATH="$FLAGCX_PATH/lib:/usr/local/lib/python3.14/dist-packages/nvidia/nccl/lib:${LD_LIBRARY_PATH:-}"
if [[ -n "${GITHUB_ENV:-}" ]]; then
    printf '%s\n' "PYTHONPATH=$PYTHONPATH" "FLAGCX_PATH=$FLAGCX_PATH" \
        "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" >> "$GITHUB_ENV"
fi
# The official CUDA image already owns the vLLM and Torch dependencies.
python3 -m pip install pytest pytest-cov pytest-timeout pytest-xdist pytest-json-report
python3 -m pip install --no-build-isolation --no-deps -e .
# Check editable resolution without prepending the working directory to sys.path.
python3 -P - <<'CHECK'
from importlib.metadata import entry_points, version
from pathlib import Path

import flagcx
import torch
import triton
import vllm._C_stable_libtorch
from vllm.platforms import current_platform
import vllm_fl

assert Path(vllm_fl.__file__).resolve() == Path("vllm_fl/__init__.py").resolve(), vllm_fl.__file__
for group, target in (("vllm.platform_plugins", "register"), ("vllm.general_plugins", "register_model")):
    entries = [ep.value for ep in entry_points(group=group, name="fl")]
    assert entries == [f"vllm_fl:{target}"], (group, entries)

assert version("vllm") == "0.36.0"
assert Path(triton.__file__).is_relative_to("/opt/fl-runtime/triton")
assert torch.distributed.is_backend_available("flagcx")
assert current_platform.vendor_name == "nvidia"
assert current_platform.dist_backend == "flagcx"
CHECK

# The dsw-hosted runners cap /dev/shm at ~64MB regardless of --ipc=host /
# --shm-size (verified: both flags reach docker create yet df still shows
# 63M). tmpfs charges 4KB per POSIX semaphore file, and the unit pass's 16
# xdist workers x flag_gems' ~1k libentry locks exceed ~15.7K files. The
# job container is privileged, so remount a private 32g tmpfs — but ONLY
# when the inherited shm is too small for the burst; hosts with a real
# large shm (a100 pool) are left untouched.
shm_kb=$(df -k --output=avail /dev/shm | tail -1 | tr -d ' ')
if [ "${shm_kb:-0}" -lt 1048576 ] 2>/dev/null; then
    mount -t tmpfs -o size=32g,mode=1777 tmpfs /dev/shm
    echo "remounted /dev/shm at 32g (inherited avail was ${shm_kb}KB)"
    df -h /dev/shm | tail -1
fi
