#!/bin/bash
# Copyright (c) 2025 BAAI. All rights reserved.
# Install this checkout without changing the image's native vLLM CUDA/FL runtime.
set -euo pipefail

export PIP_BREAK_SYSTEM_PACKAGES=1
if [[ ! -f /opt/fl-runtime/triton/__init__.py || ! -f /opt/fl-runtime/flagcx/lib/libflagcx.so ]]; then
    echo "Missing NVIDIA runtime. Use the Harbor image pinned in .github/configs/nvidia.yml." >&2
    exit 1
fi
# Check the native worker API before installing the editable checkout.
python3 - <<'CHECK'
import sys
from importlib.metadata import version
from packaging.version import Version

if not (3, 11) <= sys.version_info[:2] <= (3, 14):
    sys.exit(f"NVIDIA CI requires Python 3.11–3.14, got {sys.version.split()[0]}")
native = version("vllm")
if Version(native).base_version != "0.36.0" or Version(native).is_prerelease:
    sys.exit(f"NVIDIA CI requires vLLM 0.36.0, got {native}")
CHECK

git config --global --add safe.directory "$(pwd)"

export PYTHONPATH="/opt/fl-runtime${PYTHONPATH:+:$PYTHONPATH}"
export FLAGCX_PATH=/opt/fl-runtime/flagcx
purelib=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export LD_LIBRARY_PATH="$FLAGCX_PATH/lib:$purelib/nvidia/nccl/lib:${LD_LIBRARY_PATH:-}"
if [[ -n "${GITHUB_ENV:-}" ]]; then
    printf '%s\n' "PYTHONPATH=$PYTHONPATH" "FLAGCX_PATH=$FLAGCX_PATH" \
        "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" >> "$GITHUB_ENV"
fi
# The tagged image includes the test tools and all runtime dependencies.
python3 -m pip install --no-index --no-build-isolation --no-deps -e .
# Check editable resolution without prepending the working directory to sys.path.
python3 -P - <<'CHECK'
import sys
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

# Reference versions in the tested image. The runtime checks below are mandatory.
# FlagGems snapshot (2026-12-26 UTC):
# https://github.com/flagos-ai/FlagGems/commit/bc97c4f42c34327472d233561a4b5c3b924a5059
for package, expected in {
    "torch": "2.14.0",
    "flag-gems": "5.6.0.dev0+gbc97c4f42",
    "flaggems-vllm": "0.3.0.dev1",
    "flagtree": "0.8.0",
    "flagcx": "0.15.0rc1",
    "triton": "3.8.0",
}.items():
    # FlagTree provides the active Triton module alongside the stock wheel.
    actual = triton.__version__ if package == "triton" else version(package)
    if package == "torch":
        actual = actual.split("+", 1)[0]
    if actual != expected:
        print(f"::warning::NVIDIA {package} version {actual} differs from tested {expected}",
              file=sys.stderr)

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
