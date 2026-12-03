# syntax=docker/dockerfile:1

# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-mthreads-musa5.2.0:2.3.0
ARG FLAGOS_MUSA_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-mthreads/simple

# ---------- base stage ----------
FROM ${BUILD_BASE_IMAGE} AS base

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

ARG VLLM_VERSION=0.32.0+flagos
ARG FLAGGEMS_VLLM_VERSION=0.3.0.dev20261126
ARG FLAGOS_MUSA_INDEX_URL

# Install FlagGems-vLLM
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --extra-index-url "${FLAGOS_MUSA_INDEX_URL}" \
        "flaggems-vllm==${FLAGGEMS_VLLM_VERSION}"

# Install vLLM with the MUSA OpenCV wheel to preserve the Runtime NumPy ABI.
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --extra-index-url "${FLAGOS_MUSA_INDEX_URL}" \
        "opencv-python-headless==5.1.0.95+flagos" \
        "vllm==${VLLM_VERSION}"

# Provide the Python 3.11 names used by vLLM and its dependencies on Python 3.10.
RUN python - <<'PYTHON'
from pathlib import Path
from sysconfig import get_path

site_packages = Path(get_path("purelib"))
(site_packages / "vllm_fl_py310_compat.py").write_text('''import datetime
import enum
import typing

import typing_extensions

for name in ("Never", "Self", "assert_never", "NotRequired", "Required", "LiteralString"):
    if not hasattr(typing, name):
        setattr(typing, name, getattr(typing_extensions, name))

if not hasattr(datetime, "UTC"):
    datetime.UTC = datetime.timezone.utc

if not hasattr(enum, "StrEnum"):
    class StrEnum(str, enum.Enum):
        __str__ = str.__str__

        @staticmethod
        def _generate_next_value_(name, start, count, last_values):
            return name.lower()

    enum.StrEnum = StrEnum
''', encoding="utf-8")
(site_packages / "zz_vllm_fl_py310_compat.pth").write_text(
    "import vllm_fl_py310_compat\n", encoding="utf-8"
)
PYTHON

WORKDIR /workspace


# ---------- dev stage ----------
FROM base AS dev

# Install dev/test tools
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        pytest \
        "pytest-xdist>=3.0.0" \
        pytest-cov \
        pytest-timeout \
        pytest-metadata \
        pytest-json-report \
        decorator \
        "modelscope==1.35.3" \
        "setuptools>=77.0.3,<81.0.0" \
        "setuptools-scm>=8.0" \
        wheel


# ---------- test stage ----------
FROM base AS test

# Minimal test environment - inherits vLLM and FlagGems from base

LABEL maintainer="FlagOS Contributors" \
      description="FlagOS vLLM-Plugin-FL environment with FlagGems"
