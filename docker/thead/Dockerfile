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

# FlagOS Runtime 2.3.0 for T-Head PPU 2.2.1. The runtime already carries
# Python 3.12, the vendor Torch 2.13.0+v0.2.0.ppu2.2.1 stack, PPU
# FlagTree/Triton and the PPU SDK; only the vLLM 0.32 stack, FlagGems and the
# PPU FlashAttention wheel are added on top.
ARG THEAD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-thead-ppu2.2.1:2.3.0@sha256:ae1efdf687406f859ced6828662e5105f8ce4423283acb7d57000831130d1ff5
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple

# ---------- base stage ----------
FROM ${THEAD_BASE_IMAGE} AS base

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

ARG VLLM_VERSION=0.32.0
# The vendor publishes vLLM as 0.32.0+flagos; VLLM_VERSION stays the plain
# upstream version so build.sh can keep passing it unchanged.
# Named FLAGGEMS_PIN, not FLAGGEMS_VERSION: a build ARG is visible as an
# environment variable to every RUN shell, and the Runtime's BASH_ENV hook may
# take that name as a request to install that exact FlagGems from the daily
# index, which would abort once the daily line rotates.
ARG FLAGGEMS_PIN=5.5.0.dev20261129
ARG FLAGGEMS_VLLM_VERSION=0.3.0.dev20261129
ARG FLAGCX_VERSION=0.14.1+ppu2.2.1
ARG FLASH_ATTN_VERSION=3.0.0+v0.2.0.ppu2.2.1
ARG INDEX_URL=https://pypi.org/simple
ARG EXTRA_INDEX_URL
ARG THEAD_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-thead/simple
ARG FLAGOS_DAILY_INDEX_URL

ENV FLAGCX_PATH=/flagos/lib/python3.12/site-packages/flagcx \
    VLLM_PLUGINS=fl \
    VLLM_TARGET_DEVICE=empty \
    VLLM_VENDOR="" \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
    GEMS_VENDOR=thead \
    USE_FLAGGEMS=1

# Install vLLM alongside the vendor Torch/FlagCX builds the Runtime carries
RUN PYTHONPATH=/opt/triton \
    PIP_EXTRA_INDEX_URL="${THEAD_INDEX_URL}${EXTRA_INDEX_URL:+ ${EXTRA_INDEX_URL}}" \
    pip install --no-cache-dir \
        --index-url "${INDEX_URL}" \
        "torch==2.13.0+v0.2.0.ppu2.2.1" \
        "torchvision==0.28.0+v0.1.0.ppu2.2.0" \
        "torchaudio==2.11.0+v0.1.0.ppu2.2.0" \
        "numpy==1.26.4" \
        "flagcx==${FLAGCX_VERSION}" \
        "vllm==${VLLM_VERSION}+flagos"

# Install FlagGems and FlagGems-vLLM from the daily index
RUN pip install --no-cache-dir --no-deps \
        "flag-gems==${FLAGGEMS_PIN}" --extra-index-url "${FLAGOS_DAILY_INDEX_URL}" \
        "flaggems-vllm==${FLAGGEMS_VLLM_VERSION}"

# Install the PPU FlashAttention build the vendor stack expects
RUN pip install --no-cache-dir --no-deps \
        "flash-attn-3==${FLASH_ATTN_VERSION}" --extra-index-url "${THEAD_INDEX_URL}"

WORKDIR /workspace


# ---------- dev stage ----------
FROM base AS dev

ARG INDEX_URL=https://pypi.org/simple
ARG EXTRA_INDEX_URL

# Install dev/test tools
RUN PIP_EXTRA_INDEX_URL="${EXTRA_INDEX_URL:-}" \
    PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --index-url "${INDEX_URL}" \
        pytest \
        "pytest-xdist>=3.0.0" \
        pytest-cov \
        pytest-timeout \
        pytest-json-report \
        pytest-metadata \
        "numpy==1.26.4" \
        requests \
        decorator \
        modelscope==1.35.3 \
        # FlagGems declares PyYAML==6.0.1, sqlalchemy<2.1 and packaging>=26
        pyyaml==6.0.1 \
        "packaging>=26.0" \
        openai \
        pillow \
        "sqlalchemy>=1.4.31,<2.1" \
        ruff \
        pre-commit \
        # Required by the plugin's editable install in CI, which setup.sh runs
        # with --no-build-isolation
        ninja \
        cmake \
        pybind11 \
        "setuptools>=77.0.3,<81.0.0" \
        "setuptools-scm>=8.0" \
        wheel \
        scikit-build-core==0.11


# ---------- test stage ----------
FROM base AS test

# Install vLLM-Plugin-FL wheel package for SVT

# Minimal test environment - inherits vLLM and FlagGems from base
LABEL maintainer="FlagOS Contributors" \
      description="FlagOS vLLM-Plugin-FL environment with FlagGems for T-Head PPU 2.2.1"
