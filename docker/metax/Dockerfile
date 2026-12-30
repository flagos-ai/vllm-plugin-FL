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

ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-metax-maca3.10.1.11:2.3.0@sha256:4b4dae74dacdabf275fd3ea01b48770de30377d3f05dcb875bcfa9f0e867475a
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG FLAGOS_METAX_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-metax/simple

# ---------- base stage ----------
FROM ${BUILD_BASE_IMAGE} AS base

SHELL ["/bin/bash", "-c"]

ARG VLLM_VERSION=0.32.0+flagos
ARG FLAGGEMS_VLLM_VERSION=0.3.0.dev20261129
ARG FLAGOS_DAILY_INDEX_URL
ARG FLAGOS_METAX_INDEX_URL

# Install FlagGems-vLLM
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --extra-index-url "${FLAGOS_DAILY_INDEX_URL}" \
        "flaggems-vllm==${FLAGGEMS_VLLM_VERSION}"

# Install vLLM
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --extra-index-url "${FLAGOS_METAX_INDEX_URL}" \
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
        pytest-json-report \
        "scipy==1.14.1" \
        av \
        soundfile \
        soxr \
        "mistral_common[audio]" \
        decorator \
        modelscope \
        "setuptools-scm>=8.0" \
        scikit-build-core==0.11

ENV GEMS_VENDOR=metax

# ---------- test stage ----------
FROM base AS test

# Minimal test environment - inherits vLLM and FlagGems from base
LABEL maintainer="FlagOS Contributors" \
      description="FlagOS vLLM-Plugin-FL environment with FlagGems"
