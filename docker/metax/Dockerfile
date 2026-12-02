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

ARG VLLM_VERSION=0.32.0+flagos
ARG FLAGGEMS_VLLM_VERSION=0.3.0.dev20261129
ARG FLAGOS_DAILY_INDEX_URL
ARG FLAGOS_METAX_INDEX_URL
ARG INDEX_URL=https://pypi.org/simple
ARG EXTRA_INDEX_URL

# Preserve the Runtime's MACA-native Python packages during dependency resolution.
COPY .github/scripts/metax/runtime_constraints.py /opt/metax-stack/runtime_constraints.py
RUN python /opt/metax-stack/runtime_constraints.py capture /opt/metax-stack

# Install FlagGems-vLLM
RUN PIP_EXTRA_INDEX_URL="${FLAGOS_DAILY_INDEX_URL}${EXTRA_INDEX_URL:+ ${EXTRA_INDEX_URL}}" \
    python -m pip install --no-cache-dir \
        --index-url "${INDEX_URL}" \
        --constraint /opt/metax-stack/native-overrides.txt \
        "flaggems-vllm==${FLAGGEMS_VLLM_VERSION}"

# Install vLLM
RUN PIP_EXTRA_INDEX_URL="${FLAGOS_METAX_INDEX_URL}${EXTRA_INDEX_URL:+ ${EXTRA_INDEX_URL}}" \
    python -m pip install --no-cache-dir \
        --index-url "${INDEX_URL}" \
        --constraint /opt/metax-stack/native-overrides.txt \
        "vllm==${VLLM_VERSION}" \
    && python /opt/metax-stack/runtime_constraints.py verify /opt/metax-stack --vllm-version "${VLLM_VERSION}"

WORKDIR /workspace


# ---------- dev stage ----------
FROM base AS dev

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
    && rm -rf /var/lib/apt/lists/*

# Install dev/test tools and the vLLM audio dependencies.
RUN PIP_EXTRA_INDEX_URL="${EXTRA_INDEX_URL:-}" \
    python -m pip install --no-cache-dir \
        --index-url "${INDEX_URL}" \
        --constraint /opt/metax-stack/native-overrides.txt \
        pytest \
        "pytest-xdist>=3.0.0" \
        pytest-cov \
        pytest-timeout \
        pytest-metadata \
        pytest-json-report \
        "scipy==1.14.1" \
        av \
        soundfile \
        soxr \
        "mistral_common[audio]" \
        decorator \
        modelscope \
        ruff \
        pre-commit \
        cmake \
        "setuptools>=77.0.3,<81.0.0" \
        "setuptools-scm>=8.0" \
        wheel \
        scikit-build-core==0.11 \
        pybind11 \
    && python /opt/metax-stack/runtime_constraints.py verify /opt/metax-stack


# ---------- test stage ----------
FROM base AS test

# Minimal SVT environment - inherits vLLM and FlagGems from base.
LABEL maintainer="FlagOS Contributors" \
      description="FlagOS vLLM-Plugin-FL environment with FlagGems"
