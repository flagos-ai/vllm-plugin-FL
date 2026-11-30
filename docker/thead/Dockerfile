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

# ---------- base stage ----------
FROM ${THEAD_BASE_IMAGE} AS base

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

ARG VLLM_VERSION=0.32.0
ARG VLLM_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-thead/packages/vllm/0.32.0+flagos/vllm-0.32.0+flagos-py3-none-any.whl
ARG VLLM_WHEEL_SHA256=ab55d53def642e67070b3645ca8f5928e9230f0ff013d35eba9fabc5d7628d12
ARG FLAGCX_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-thead/packages/flagcx/0.14.1+ppu2.2.1/flagcx-0.14.1+ppu2.2.1-cp312-cp312-linux_x86_64.whl
ARG FLAGCX_WHEEL_SHA256=ee1c508167f5c2cfb43b785ea1e3ab6b10af4bc7fc536f8c972e5fa1014c156b
# Named FLAGGEMS_PIN, not FLAGGEMS_VERSION: a build ARG is visible as an
# environment variable to every RUN shell, and the Runtime's BASH_ENV hook may
# take that name as a request to install that exact FlagGems from the daily
# index, which would abort once the daily line rotates.
ARG FLAGGEMS_PIN=5.5.0.dev20261129
ARG FLAGGEMS_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-daily/packages/flag-gems/5.5.0.dev20261129/flag_gems-5.5.0.dev20261129-py3-none-any.whl
ARG FLAGGEMS_WHEEL_SHA256=3a536c9688b1484ad18dbb3272baa3bb8165594b5ec29d2cb99a02c99a55bdb7
ARG FLAGGEMS_VLLM_VERSION=0.3.0.dev20261129
ARG FLAGGEMS_VLLM_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-daily/packages/flaggems-vllm/0.3.0.dev20261129/flaggems_vllm-0.3.0.dev20261129-py3-none-any.whl
ARG FLAGGEMS_VLLM_WHEEL_SHA256=cb2193e5574d0c1a8273d49c2e18af6e010348d65ab29d42669cba06f3b83c10
ARG FLASH_ATTN_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-thead/packages/flash-attn-3/3.0.0+v0.2.0.ppu2.2.1/flash_attn_3-3.0.0+v0.2.0.ppu2.2.1-cp312-cp312-linux_x86_64.whl
ARG FLASH_ATTN_WHEEL_SHA256=4d625b145ab0aeca4046e5e16cad0b572be1db1efaa547701a69cfb8853ba90c
ARG INDEX_URL=https://pypi.org/simple
ARG EXTRA_INDEX_URL
ARG THEAD_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-thead/simple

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
        "flagcx @ ${FLAGCX_WHEEL_URL}#sha256=${FLAGCX_WHEEL_SHA256}" \
        "vllm @ ${VLLM_WHEEL_URL}#sha256=${VLLM_WHEEL_SHA256}"

# Install FlagGems and FlagGems-vLLM without re-resolving the Runtime stack
RUN pip install --no-cache-dir --no-deps \
        "flag-gems @ ${FLAGGEMS_WHEEL_URL}#sha256=${FLAGGEMS_WHEEL_SHA256}" \
        "flaggems-vllm @ ${FLAGGEMS_VLLM_WHEEL_URL}#sha256=${FLAGGEMS_VLLM_WHEEL_SHA256}"

# Install the PPU FlashAttention build the vendor stack expects
RUN pip install --no-cache-dir --no-deps \
        "flash-attn-3 @ ${FLASH_ATTN_WHEEL_URL}#sha256=${FLASH_ATTN_WHEEL_SHA256}"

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
        pyyaml \
        openai \
        pillow \
        sqlalchemy \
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
