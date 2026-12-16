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
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG FLAGOS_MUSA_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-mthreads/simple
ARG FLAGOS_230_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-230/simple

# ---------- base stage ----------
FROM ${BUILD_BASE_IMAGE} AS base

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

ARG VLLM_VERSION=0.32.0+flagos
ARG FLAGGEMS_VLLM_VERSION=0.3.0.dev20261203
# Do not name this FLAGGEMS_VERSION: the Runtime BASH_ENV hook auto-installs
# that env var from the vendor/daily indexes before each RUN command runs.
ARG FLAGGEMS_PIN=5.5.0rc1.post20261216
ARG TORCHADA_VERSION=0.1.54
ARG FLAGOS_DAILY_INDEX_URL
ARG FLAGOS_MUSA_INDEX_URL
ARG FLAGOS_230_INDEX_URL

# Install FlagGems and TorchAda
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir --no-deps \
        --extra-index-url "${FLAGOS_230_INDEX_URL}" \
        --extra-index-url "${FLAGOS_DAILY_INDEX_URL}" \
        "flag_gems==${FLAGGEMS_PIN}" \
        "torchada==${TORCHADA_VERSION}"

# Install FlagGems-vLLM
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --extra-index-url "${FLAGOS_DAILY_INDEX_URL}" \
        "flaggems-vllm==${FLAGGEMS_VLLM_VERSION}"

# Install vLLM
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --extra-index-url "${FLAGOS_MUSA_INDEX_URL}" \
        "vllm==${VLLM_VERSION}"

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
