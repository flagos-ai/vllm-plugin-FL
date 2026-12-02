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

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

# The Runtime provides Python via /flagos/bin. Expose FlagTree's triton in every stage.
ENV PYTHONPATH=/opt/flagtree
ENV GEMS_VENDOR=metax \
    VLLM_PLUGINS=fl \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800

ARG VLLM_VERSION=0.32.0+flagos
ARG FLAGGEMS_VLLM_VERSION=0.3.0.dev20261129
ARG FLAGOS_DAILY_INDEX_URL
ARG FLAGOS_METAX_INDEX_URL
ARG INDEX_URL=https://pypi.org/simple
ARG EXTRA_INDEX_URL

# Keep pip on the Runtime's native stack and the selected vLLM wheel.
RUN printf '%s\n' \
        'torch==2.13.0+metax3.10.1.3' \
        'triton==3.6.0+metax3.10.1.3torch2.13' \
        'flagtree==0.7.0+metax3.6' \
        'flag-gems==5.4.0' \
        'numpy==1.26.4' \
        "vllm==${VLLM_VERSION}" \
        > /opt/metax-pip-constraints.txt

# Install FlagGems-vLLM from the FlagOS daily index.
RUN PIP_EXTRA_INDEX_URL="${FLAGOS_DAILY_INDEX_URL}${EXTRA_INDEX_URL:+ ${EXTRA_INDEX_URL}}" \
    python -m pip install --no-cache-dir \
        --index-url "${INDEX_URL}" \
        --constraint /opt/metax-pip-constraints.txt \
        "flaggems-vllm==${FLAGGEMS_VLLM_VERSION}"

# Install the MetaX vLLM wheel from the vendor index.
RUN PIP_EXTRA_INDEX_URL="${FLAGOS_METAX_INDEX_URL}${EXTRA_INDEX_URL:+ ${EXTRA_INDEX_URL}}" \
    python -m pip install --no-cache-dir \
        --index-url "${INDEX_URL}" \
        --constraint /opt/metax-pip-constraints.txt \
        "vllm==${VLLM_VERSION}"

WORKDIR /workspace


# ---------- dev stage ----------
FROM base AS dev

# Install system tools for checkout and plugin builds.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies for UT, FT, E2E and benchmark.
RUN PIP_EXTRA_INDEX_URL="${EXTRA_INDEX_URL:-}" \
    python -m pip install --no-cache-dir \
        --index-url "${INDEX_URL}" \
        --constraint /opt/metax-pip-constraints.txt \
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
        cmake \
        "setuptools>=77.0.3,<81.0.0" \
        "setuptools-scm>=8.0" \
        wheel \
        scikit-build-core==0.11 \
        pybind11


# ---------- test stage ----------
FROM base AS test

# Minimal SVT environment with the vLLM and FlagGems stack inherited from base.
# Install the plugin under test separately.
LABEL maintainer="FlagOS Contributors" \
      description="FlagOS vLLM-Plugin-FL environment with FlagGems"
