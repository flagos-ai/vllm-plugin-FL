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

# FlagOS Runtime 2.3.0 for Kunlunxin XRE 5.37.1. The runtime already carries
# Python 3.12, the vendor Torch 2.9.0+cu129 stack, FlagCX 0.14.1+xre5.37.1 and
# the XPU user-mode driver; only the vLLM 0.32 stack and the pinned FlagGems
# providers are added on top.
ARG KUNLUNXIN_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-kunlunxin-xre5.37.1:2.3.0@sha256:185c1f3d548585f6c643ee125ec2f9e414d070def9e568df829cf52612be884d

# ---------- base stage ----------
FROM ${KUNLUNXIN_BASE_IMAGE} AS base

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

ARG VLLM_VERSION=0.32.0
ARG VLLM_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-kunlunxin/packages/vllm/0.32.0+flagos/vllm-0.32.0+flagos-py3-none-any.whl
ARG VLLM_WHEEL_SHA256=8baa90e2021036078c1b254ae419a22d416e3106264963bfd6e2e364f81fbe2d
ARG FLAGCX_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-kunlunxin/packages/flagcx/0.14.1+xre5.37.1/flagcx-0.14.1+xre5.37.1-cp312-cp312-linux_x86_64.whl
ARG FLAGCX_WHEEL_SHA256=866e176f2bf036f82d6102ba6145c4678446e7e47e4340f77e502d172bc5026e
# Named FLAGGEMS_PIN, not FLAGGEMS_VERSION: a build ARG is visible as an
# environment variable to every RUN shell, and a runtime hook may take that name
# as a request to install that exact FlagGems from the daily index.
ARG FLAGGEMS_PIN=5.5.0.dev20261129
ARG FLAGGEMS_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-daily/packages/flag-gems/5.5.0.dev20261129/flag_gems-5.5.0.dev20261129-py3-none-any.whl
ARG FLAGGEMS_WHEEL_SHA256=3a536c9688b1484ad18dbb3272baa3bb8165594b5ec29d2cb99a02c99a55bdb7
ARG FLAGGEMS_VLLM_COMMIT=8ae5c22f5af6d650216f881c329c4dff20c182e1
ARG FLAGGEMS_VLLM_SHA256=eab3544a5a6a2efaf7b3465a04ea0f867f77cfbe144ed7f2b8ad20c7b28bb36c
ARG INDEX_URL=https://pypi.org/simple
ARG EXTRA_INDEX_URL
ARG KUNLUNXIN_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-kunlunxin/simple

# Use vendor ops during multimodal profiling on P800
ENV GEMS_VENDOR=kunlunxin \
    VLLM_PLUGINS=fl \
    USE_FLAGGEMS=1 \
    VLLM_FL_PREFER=flagos

# Install vLLM alongside the vendor Torch/FlagCX builds the Runtime carries
RUN PYTHONPATH=/opt/triton \
    PIP_EXTRA_INDEX_URL="${KUNLUNXIN_INDEX_URL}${EXTRA_INDEX_URL:+ $EXTRA_INDEX_URL}" \
    pip install --no-cache-dir \
        --index-url "${INDEX_URL:-https://pypi.org/simple}" \
        "torch==2.9.0+cu129" \
        "torchvision==0.24.0+cu129" \
        "torchaudio==2.9.0+cu129" \
        "flagcx @ ${FLAGCX_WHEEL_URL}#sha256=${FLAGCX_WHEEL_SHA256}" \
        "numpy==1.26.4" \
        "regex==2026.4.4" \
        "vllm @ ${VLLM_WHEEL_URL}#sha256=${VLLM_WHEEL_SHA256}"

# Install FlagGems and FlagGems-vLLM without re-resolving the Runtime stack.
# P800 Runner V2 needs the pinned provider for sampling and grammar masking.
RUN pip install --no-cache-dir --no-deps \
        "flag-gems @ ${FLAGGEMS_WHEEL_URL}#sha256=${FLAGGEMS_WHEEL_SHA256}" \
    && PYTHONPATH=/opt/triton \
        pip install --no-cache-dir --no-deps --no-build-isolation \
            "flaggems-vllm @ https://codeload.github.com/flagos-ai/FlagGems-vllm/tar.gz/${FLAGGEMS_VLLM_COMMIT}#sha256=${FLAGGEMS_VLLM_SHA256}"

WORKDIR /workspace


# ---------- dev stage ----------
FROM base AS dev

ARG INDEX_URL=https://pypi.org/simple
ARG EXTRA_INDEX_URL

# Install dev/test tools
RUN PIP_EXTRA_INDEX_URL="${EXTRA_INDEX_URL:-}" \
    PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --index-url "${INDEX_URL:-https://pypi.org/simple}" \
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
        "cmake>=3.26" \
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
      description="FlagOS vLLM-Plugin-FL environment with FlagGems for Kunlunxin XRE 5.37.1"
