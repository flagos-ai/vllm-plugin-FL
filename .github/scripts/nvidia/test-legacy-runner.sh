#!/usr/bin/env bash
# Copyright (c) 2026 BAAI. All rights reserved.
set -euo pipefail

export PYTHONPATH="$PWD:/opt/triton"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export OMP_NUM_THREADS=1
git config --global --add safe.directory "$PWD"
python3 -m pip install --no-build-isolation --no-deps -e .
python3 - <<'PY'
from pathlib import Path

import vllm
import vllm_fl

assert vllm.__version__.split("+")[0] == "0.32.0", vllm.__version__
assert Path(vllm_fl.__file__).resolve() == Path("vllm_fl/__init__.py").resolve()
PY
python3 -m pytest --platform nvidia -q -rs --junitxml=legacy-runner.xml tests/compatibility/vllm_032
python3 - <<'PY'
import xml.etree.ElementTree as ET

suite = ET.parse("legacy-runner.xml")
if suite.find(".//skipped") is not None:
    raise SystemExit("Every legacy runner contract must execute")
PY
