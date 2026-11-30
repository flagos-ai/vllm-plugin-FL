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

# ---------- base stage ----------
FROM ${ILUVATAR_BASE_IMAGE} AS base

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

ARG VLLM_VERSION=0.32.0
ARG VLLM_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-iluvatar/packages/vllm/0.32.0+flagos/vllm-0.32.0+flagos-py3-none-any.whl
ARG VLLM_WHEEL_SHA256=ab55d53def642e67070b3645ca8f5928e9230f0ff013d35eba9fabc5d7628d12
# Named FLAGGEMS_PIN, not FLAGGEMS_VERSION: a build ARG is visible as an
# environment variable to every RUN shell, and the Runtime's BASH_ENV hook takes
# that name as a request to install that exact FlagGems from the daily index.
# The daily line rotates, so the request would abort the build before the pinned
# wheel below is installed.
ARG FLAGGEMS_PIN=5.5.0.dev20261129
ARG FLAGGEMS_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-daily/packages/flag-gems/5.5.0.dev20261129/flag_gems-5.5.0.dev20261129-py3-none-any.whl
ARG FLAGGEMS_WHEEL_SHA256=3a536c9688b1484ad18dbb3272baa3bb8165594b5ec29d2cb99a02c99a55bdb7
ARG FLAGGEMS_VLLM_VERSION=0.3.0.dev20261129
ARG FLAGGEMS_VLLM_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-daily/packages/flaggems-vllm/0.3.0.dev20261129/flaggems_vllm-0.3.0.dev20261129-py3-none-any.whl
ARG FLAGGEMS_VLLM_WHEEL_SHA256=cb2193e5574d0c1a8273d49c2e18af6e010348d65ab29d42669cba06f3b83c10
# vLLM's metadata requires this exact build, so it is pinned the same way as
# the wheels above: by URL and SHA-256, never by "whatever the index resolves".
ARG OPENCV_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-iluvatar/packages/opencv-python-headless/5.1.0.95+flagos/opencv_python_headless-5.1.0.95+flagos-cp37-abi3-manylinux_2_17_x86_64.whl
ARG OPENCV_WHEEL_SHA256=5a4424b67ccf9482198c6f881c10038029844df5ec16cf2066a4422089b4944d
ARG INDEX_URL=https://pypi.org/simple
ARG VENDOR_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-iluvatar/simple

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
        "opencv-python-headless @ ${OPENCV_WHEEL_URL}#sha256=${OPENCV_WHEEL_SHA256}" \
        "compressed-tensors==0.17.0+flagos" \
        "xgrammar==0.2.8+flagos" \
        "vllm @ ${VLLM_WHEEL_URL}#sha256=${VLLM_WHEEL_SHA256}"

# Install FlagGems and FlagGems-vLLM without re-resolving the Runtime stack
RUN pip install --no-cache-dir --no-deps \
        "flag-gems @ ${FLAGGEMS_WHEEL_URL}#sha256=${FLAGGEMS_WHEEL_SHA256}" \
        "flaggems-vllm @ ${FLAGGEMS_VLLM_WHEEL_URL}#sha256=${FLAGGEMS_VLLM_WHEEL_SHA256}"

WORKDIR /workspace


# ---------- dev stage ----------
FROM base AS dev

ARG INDEX_URL=https://pypi.org/simple

# Install dev/test tools
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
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
      description="FlagOS vLLM-Plugin-FL environment with FlagGems for Iluvatar CoreX 5.0.1"
