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

# FlagOS Runtime 2.3.0 for Iluvatar CoreX 5.0.1. The runtime already carries
# Python 3.12, Torch 2.13.0+corex.5.0.1, FlagTree/Triton, FlagCX and NumPy;
# only the vLLM 0.32 stack and the pinned FlagGems providers are added on top.
ARG ILUVATAR_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-iluvatar-corex5.0.1:2.3.0@sha256:fb0280be3f2b1c7feba3b1b933dce9e6ae85690c0b7edb615d7577c1c632777c
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple

# ---------- base stage ----------
FROM ${ILUVATAR_BASE_IMAGE} AS base

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

ARG VLLM_VERSION=0.32.0
# The vendor publishes vLLM as 0.32.0+flagos; VLLM_VERSION stays the plain
# upstream version so build.sh can keep passing it unchanged.
# Named FLAGGEMS_PIN, not FLAGGEMS_VERSION: a build ARG is visible as an
# environment variable to every RUN shell, and the Runtime's BASH_ENV hook takes
# that name as a request to install that exact FlagGems from the daily index.
# The daily line rotates, so the request would abort the build before the pinned
# wheel below is installed.
ARG FLAGGEMS_PIN=5.5.0.dev20261129
ARG FLAGGEMS_VLLM_VERSION=0.3.0.dev20261129
# vLLM's metadata requires this exact build of OpenCV.
ARG OPENCV_VERSION=5.1.0.95+flagos
ARG INDEX_URL=https://pypi.org/simple
ARG VENDOR_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-iluvatar/simple
ARG FLAGOS_DAILY_INDEX_URL

ENV VLLM_PLUGINS=fl \
    GEMS_VENDOR=iluvatar

# Install vLLM alongside the vendor Torch/CoreX builds the Runtime carries
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --index-url "${INDEX_URL}" \
        --extra-index-url "${VENDOR_INDEX_URL}" \
        "torch==2.13.0+corex.5.0.1" \
        "torchvision==0.28.0+corex.5.0.1" \
        "torchaudio==2.11.0+corex.5.0.1" \
        "flagcx==0.14.1+corex5.0.1" \
        "numpy==1.26.4" \
        "opencv-python-headless==${OPENCV_VERSION}" \
        "compressed-tensors==0.17.0+flagos" \
        "xgrammar==0.2.8+flagos" \
        "vllm==${VLLM_VERSION}+flagos"

# Install FlagGems and FlagGems-vLLM from the daily index
RUN pip install --no-cache-dir --no-deps \
        "flag-gems==${FLAGGEMS_PIN}" --extra-index-url "${FLAGOS_DAILY_INDEX_URL}" \
        "flaggems-vllm==${FLAGGEMS_VLLM_VERSION}"

WORKDIR /workspace


# ---------- dev stage ----------
FROM base AS dev

ARG INDEX_URL=https://pypi.org/simple

# Install dev/test tools
RUN PYTHONPATH=/opt/triton \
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
      description="FlagOS vLLM-Plugin-FL environment with FlagGems for Iluvatar CoreX 5.0.1"
