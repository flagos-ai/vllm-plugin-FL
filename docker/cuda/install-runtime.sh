#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Keep the official Torch, CUDA libraries, vLLM and stock Triton files intact.
set -euo pipefail

wheels=$(realpath "${1:?wheel directory required}")
(cd "$wheels" && sha256sum --check SHA256SUMS)
export PIP_BREAK_SYSTEM_PACKAGES=1
python3 -m pip install 'sqlalchemy>=1.4.31,<2.1' pybind11 modelscope decorator \
    'setuptools>=78,<81' 'setuptools-scm>=8,<10' wheel scikit-build-core==0.11.0
# A private prefix avoids merging two incompatible triton/ package trees.
python3 -m pip install --no-deps --target /opt/fl-runtime "$wheels"/*.whl
# Importing vLLM loads the FlagCX Torch extension. A docker build has
# no mounted driver. Scope the base image's CUDA compatibility library
# and single-thread BLAS to this probe, never to the serving process.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    LD_LIBRARY_PATH="/usr/local/cuda/compat:${LD_LIBRARY_PATH:-}" \
    PYTHONPATH=/opt/fl-runtime python3 - <<'PY'
from importlib.metadata import version
from pathlib import Path
from importlib.util import find_spec

import torch
import flagcx
import triton

assert find_spec("vllm._C_stable_libtorch") is not None

assert version("vllm") == "0.36.0"
assert version("torch").split("+")[0] == "2.14.0"
assert version("flagtree") == "0.8.0"
assert triton.__version__ == "3.8.0"
assert Path(triton.__file__).is_relative_to("/opt/fl-runtime/triton")
assert torch.distributed.is_backend_available("flagcx")
assert version("flagcx") == "0.15.0rc1"
assert version("flag-gems") == "0.0.0+gbc97c4f42c34"
assert version("flaggems-vllm") == "0.3.0.dev1"
PY
