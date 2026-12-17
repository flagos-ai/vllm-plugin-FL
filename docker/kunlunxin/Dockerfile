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

ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-kunlunxin-xre5.37.1:2.2.0
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG FLAGOS_KUNLUNXIN_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-kunlunxin/simple

# ---------- base stage ----------
FROM ${BUILD_BASE_IMAGE} AS base

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

ARG VLLM_VERSION=0.32.0+flagos
ARG FLAGGEMS_VLLM_VERSION=0.3.0.dev20261129
ARG FLAGGEMS_VLLM_SOURCE_COMMIT=8ae5c22f5af6d650216f881c329c4dff20c182e1
ARG FLAGGEMS_VLLM_SOURCE_SHA256=eab3544a5a6a2efaf7b3465a04ea0f867f77cfbe144ed7f2b8ad20c7b28bb36c
ARG FLAGCX_VERSION=0.14.1+xre5.37.1
ARG FLAGOS_DAILY_INDEX_URL
ARG FLAGOS_KUNLUNXIN_INDEX_URL
ARG INDEX_URL=https://pypi.org/simple
ARG EXTRA_INDEX_URL
ARG PIP_INDEX_URL=${INDEX_URL}
ARG PIP_EXTRA_INDEX_URL=${EXTRA_INDEX_URL}

ENV GEMS_VENDOR=kunlunxin \
    VLLM_PLUGINS=fl \
    USE_FLAGGEMS=1 \
    VLLM_FL_PREFER=flagos

# Install the Python 3.10 Kunlunxin FlagCX bindings missing from Runtime 2.2.0.
RUN pip install --no-cache-dir --no-deps \
        --index-url "${FLAGOS_KUNLUNXIN_INDEX_URL}" \
        "flagcx==${FLAGCX_VERSION}"

# Install FlagGems-vLLM
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --extra-index-url "${FLAGOS_DAILY_INDEX_URL}" \
        "flaggems-vllm==${FLAGGEMS_VLLM_VERSION}"

# P800 Runner V2 sampling and grammar ops are not in a published FlagGems-vLLM
# wheel yet; reinstall from the pinned Kunlunxin provider source archive.
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir --no-deps --no-build-isolation --force-reinstall \
        "flaggems-vllm @ https://codeload.github.com/flagos-ai/FlagGems-vllm/tar.gz/${FLAGGEMS_VLLM_SOURCE_COMMIT}#sha256=${FLAGGEMS_VLLM_SOURCE_SHA256}"

# Install vLLM
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --extra-index-url "${FLAGOS_KUNLUNXIN_INDEX_URL}" \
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
