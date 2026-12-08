#!/bin/bash
# Copyright (c) 2025 BAAI. All rights reserved.
# Setup script for Enflame S60 CI.
set -euo pipefail

# The validated S60 image follows PEP 668; CI installs only test/plugin
# packages into its system Python, so allow pip to write there.
export PIP_BREAK_SYSTEM_PACKAGES=1

: "${VLLM_PLUGINS:?VLLM_PLUGINS is not set}"
: "${TOPS_VISIBLE_DEVICES:?TOPS_VISIBLE_DEVICES is not set}"

git config --global --add safe.directory "$(pwd)"

if [[ -n "${GITHUB_ENV:-}" ]]; then
  for name in \
    VLLM_PLUGINS \
    TOPS_VISIBLE_DEVICES \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS \
    TORCH_GCU_ENABLE_INT64_AND_UINT64 \
    ENABLE_I64_CHECK \
    TORCHGCU_INDUCTOR_ENABLE; do
    echo "${name}=${!name:-}" >> "${GITHUB_ENV}"
  done
fi

# Preserve the image's vendor SDK, vLLM and flaggems-vllm. Older CI image
# digests lack xdist, which tests/run.py and session-finish probes require.
# Resolve only this test tool (and execnet), never the project's runtime extras.
# The SDK's private pip index lacks xdist; override it for this command only.
python -m pip install --index-url https://mirrors.aliyun.com/pypi/simple 'pytest-xdist>=3.0.0,<4'

# The S60 image's setuptools predates PEP 639; the plugin's pyproject requires
# setuptools>=77 for its SPDX license expression. Build the wheel with an
# isolated newer setuptools, then install it --no-deps into the image runtime
# so vendor-pinned setuptools 69.5.1 remains untouched.
plugin_build_dir=$(mktemp -d)
trap 'rm -rf "${plugin_build_dir}"' EXIT
python -m pip install --index-url https://mirrors.aliyun.com/pypi/simple \
  --target "${plugin_build_dir}/setuptools" --no-deps 'setuptools>=77,<81'
unset PYTHONPATH
if [[ -n "${GITHUB_ENV:-}" ]]; then
  echo 'PYTHONPATH=' >> "${GITHUB_ENV}"
fi
mkdir -p "${plugin_build_dir}/wheel"
PYTHONPATH="${plugin_build_dir}/setuptools" \
  python -m pip wheel . --no-deps --no-build-isolation \
  -w "${plugin_build_dir}/wheel"
python -m pip install --break-system-packages --no-deps --force-reinstall "${plugin_build_dir}/wheel/"*.whl

python - <<'PY'
import flag_gems
import torch
import torch_gcu  # noqa: F401
import pandas  # noqa: F401
import vllm
import vllm.tool_parsers.utils  # noqa: F401
import vllm_fl

print(f"vLLM import ok: {vllm.__version__}")
print(f"vLLM-FL import ok: {vllm_fl.__file__}")
print(f"FlagGems import ok: {getattr(flag_gems, '__version__', 'unknown')}")
print(f"FlagGems vendor: {getattr(flag_gems, 'vendor_name', 'auto-detected')}")
print(f"Torch import ok: {torch.__version__}")
print(f"Accelerator available: {torch.gcu.is_available()}")
print(f"Accelerator count: {torch.gcu.device_count()}")
PY
