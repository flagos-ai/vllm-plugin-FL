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

# This Runtime digest provides Python 3.10 and the legacy xtorch_ops backend.
ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-kunlunxin-xre5.37.1:2.3.0@sha256:cc0deb9c09cd49977e754892e85f4414835d142379949cc2d66261f63b47959d

# ---------- base stage ----------
FROM ${BUILD_BASE_IMAGE} AS base

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

ARG VLLM_VERSION=0.32.0+flagos
ARG FLAGGEMS_VLLM_VERSION=0.3.0.dev20261129
ARG FLAGCX_VERSION=0.14.1+xre5.37.1
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG FLAGOS_KUNLUNXIN_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-kunlunxin/simple
ARG INDEX_URL=https://pypi.org/simple
ARG EXTRA_INDEX_URL

ENV GEMS_VENDOR=kunlunxin \
    VLLM_PLUGINS=fl \
    USE_FLAGGEMS=1 \
    VLLM_FL_PREFER=flagos

# Install FlagGems-vLLM
RUN PYTHONPATH=/opt/triton \
    PIP_EXTRA_INDEX_URL="${EXTRA_INDEX_URL:-}" \
    pip install --no-cache-dir \
        --index-url "${INDEX_URL}" \
        --extra-index-url "${FLAGOS_DAILY_INDEX_URL}" \
        "flaggems-vllm==${FLAGGEMS_VLLM_VERSION}"

# Install vLLM and the FlagCX version required for P800 tensor parallelism
RUN PYTHONPATH=/opt/triton \
    PIP_EXTRA_INDEX_URL="${EXTRA_INDEX_URL:-}" \
    pip install --no-cache-dir \
        --index-url "${INDEX_URL}" \
        --extra-index-url "${FLAGOS_KUNLUNXIN_INDEX_URL}" \
        "flagcx==${FLAGCX_VERSION}" \
        "vllm==${VLLM_VERSION}"

# Backport typing names required by vLLM on Python 3.10
RUN python - <<'PY'
from pathlib import Path
from sysconfig import get_path

module = """import typing
import typing_extensions

for name in ("Never", "Required", "NotRequired", "Self", "assert_never"):
    if not hasattr(typing, name):
        setattr(typing, name, getattr(typing_extensions, name))
"""
site_packages = Path(get_path("purelib"))
(site_packages / "zz_typing_compat.py").write_text(module, encoding="utf-8")
(site_packages / "zz_typing_compat.pth").write_text(
    "import zz_typing_compat\n", encoding="utf-8"
)
PY

WORKDIR /workspace


# ---------- dev stage ----------
FROM base AS dev

# Install dev/test tools
RUN PYTHONPATH=/opt/triton \
    PIP_EXTRA_INDEX_URL="${EXTRA_INDEX_URL:-}" \
    pip install --no-cache-dir \
        --index-url "${INDEX_URL}" \
        pytest \
        "pytest-xdist>=3.0.0" \
        pytest-cov \
        pytest-timeout \
        pytest-metadata \
        pytest-json-report \
        decorator \
        modelscope==1.35.3 \
        ruff \
        pre-commit \
        "cmake>=3.26" \
        "setuptools>=77.0.3,<81.0.0" \
        wheel \
        scikit-build-core==0.11


# ---------- test stage ----------
FROM base AS test

LABEL maintainer="FlagOS Contributors" \
      description="FlagOS vLLM-Plugin-FL environment with FlagGems"
