#!/bin/bash
# Copyright (c) 2026 BAAI. All rights reserved.
# Install the checkout into the Kunlunxin CI Runtime.
set -euo pipefail

: "${GEMS_VENDOR:?GEMS_VENDOR is not set}"
: "${VLLM_PLUGINS:?VLLM_PLUGINS is not set}"

if [[ -n "${FLAGCX_PATH:-}" && -d "$FLAGCX_PATH/build/lib" ]]; then
  export LD_LIBRARY_PATH="$FLAGCX_PATH/build/lib:/opt/kunlun/lib:${LD_LIBRARY_PATH:-}"
  if [[ -n "${GITHUB_ENV:-}" ]]; then
    printf 'FLAGCX_PATH=%s\nLD_LIBRARY_PATH=%s\n' "$FLAGCX_PATH" "$LD_LIBRARY_PATH" >> "$GITHUB_ENV"
  fi
fi

git config --global --add safe.directory "$PWD"

# The published CI image lacks the P800 sampling and grammar ops for Runner V2.
CI_FLAGGEMS_VLLM_VENDOR=kunlunxin python .github/scripts/install_flaggems_vllm.py --source-archive

# P800 tests use the Python operator schemas, which the CUDA extension suppresses.
VLLM_VENDOR="" python -m pip install --no-build-isolation --no-deps -e .

python - <<'PYCODE'
from importlib.util import find_spec
from pathlib import Path

import triton
from vllm.platforms import current_platform

assert find_spec("vllm_fl._C") is None, "P800 CI requires a Python-only checkout"
assert Path(triton.__file__).resolve().is_relative_to("/opt/flagtree"), triton.__file__
assert current_platform.vendor_name == "kunlunxin", current_platform
PYCODE
