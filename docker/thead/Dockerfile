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

ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-thead-ppu2.2.1:2.3.0@sha256:ae1efdf687406f859ced6828662e5105f8ce4423283acb7d57000831130d1ff5
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG FLAGOS_THEAD_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-thead/simple

# ---------- base stage ----------
FROM ${BUILD_BASE_IMAGE} AS base

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

ARG VLLM_VERSION=0.32.0+flagos
ARG FLAGGEMS_PIN=5.5.0.dev20261129
ARG FLAGGEMS_VLLM_VERSION=0.3.0.dev20261129
ARG FLASH_ATTN_VERSION=3.0.0+v0.2.0.ppu2.2.1
ARG FLAGOS_DAILY_INDEX_URL
ARG FLAGOS_THEAD_INDEX_URL
ARG INDEX_URL=https://pypi.org/simple
ARG EXTRA_INDEX_URL

ENV FLAGCX_PATH=/flagos/lib/python3.12/site-packages/flagcx \
    VLLM_PLUGINS=fl \
    VLLM_TARGET_DEVICE=empty \
    VLLM_VENDOR="" \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
    GEMS_VENDOR=thead \
    USE_FLAGGEMS=1

# Install FlagGems-vLLM
# Keep the FlagGems build with the PPU split-KV fix.
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --extra-index-url "${FLAGOS_DAILY_INDEX_URL}" \
        "flag-gems==${FLAGGEMS_PIN}" \
        "flaggems-vllm==${FLAGGEMS_VLLM_VERSION}"

# Install vLLM
RUN PYTHONPATH=/opt/triton \
    PIP_EXTRA_INDEX_URL="${EXTRA_INDEX_URL:-}" \
    pip install --no-cache-dir \
        --index-url "${INDEX_URL}" \
        --extra-index-url "${FLAGOS_THEAD_INDEX_URL}" \
        "vllm==${VLLM_VERSION}"

# Install PPU FlashAttention
RUN PYTHONPATH=/opt/triton \
    PIP_EXTRA_INDEX_URL="${EXTRA_INDEX_URL:-}" \
    pip install --no-cache-dir --no-deps \
        --index-url "${INDEX_URL}" \
        --extra-index-url "${FLAGOS_THEAD_INDEX_URL}" \
        "flash-attn-3==${FLASH_ATTN_VERSION}"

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
        cmake \
        "setuptools>=77.0.3,<81.0.0" \
        wheel \
        scikit-build-core==0.11


# ---------- test stage ----------
FROM base AS test

# Install vLLM-Plugin-FL wheel package for SVT

# Minimal test environment - inherits vLLM and FlagGems from base
LABEL maintainer="FlagOS Contributors" \
      description="FlagOS vLLM-Plugin-FL environment with FlagGems"
