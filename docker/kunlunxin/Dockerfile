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
# Python 3.10, the vendor Torch 2.9.0+cu129 stack, FlagCX 0.14.1+xre5.37.1,
# xtorch_ops and the XPU user-mode driver; only the vLLM 0.32 stack and the
# pinned FlagGems providers are added on top. Python 3.10 is intentional: the
# vendor attention backend (and the published plugin and CI images) require
# xtorch_ops, which the Python 3.12 rebuild of this Runtime no longer ships and
# Nexus publishes only as a cp310 wheel.
ARG KUNLUNXIN_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-kunlunxin-xre5.37.1:2.3.0@sha256:cc0deb9c09cd49977e754892e85f4414835d142379949cc2d66261f63b47959d
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple

# ---------- base stage ----------
FROM ${KUNLUNXIN_BASE_IMAGE} AS base

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

ARG VLLM_VERSION=0.32.0
# The vendor publishes vLLM as 0.32.0+flagos; VLLM_VERSION stays the plain
# upstream version so build.sh can keep passing it unchanged.
ARG FLAGGEMS_PIN=5.5.0.dev20261129
ARG FLAGGEMS_VLLM_VERSION=0.3.0.dev20261129
ARG FLAGCX_VERSION=0.14.1+xre5.37.1
ARG INDEX_URL=https://pypi.org/simple
ARG EXTRA_INDEX_URL
ARG KUNLUNXIN_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-kunlunxin/simple
ARG FLAGOS_DAILY_INDEX_URL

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
        "flagcx==${FLAGCX_VERSION}" \
        "numpy==1.26.4" \
        "regex==2026.4.4" \
        "vllm==${VLLM_VERSION}+flagos"

# Install FlagGems and FlagGems-vLLM from the daily index.
# P800 Runner V2 needs the pinned provider for sampling and grammar masking.
RUN pip install --no-cache-dir --no-deps \
        "flag-gems==${FLAGGEMS_PIN}" --extra-index-url "${FLAGOS_DAILY_INDEX_URL}" \
        "flaggems-vllm==${FLAGGEMS_VLLM_VERSION}"

# The vendor republished vllm 0.32.0+flagos in place on 2026-11-30. The new
# wheel imports typing names added in Python 3.11 (Never, Required,
# NotRequired, Self, assert_never) without declaring Requires-Python, while
# this Runtime stays on Python 3.10 because xtorch_ops ships only for cp310.
# Install a start-up hook that aliases the names from typing_extensions, so
# vLLM, the plugin and setup.sh import unchanged in every process.
RUN site="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
    && printf '%s\n' \
        '"""Alias Python 3.11 typing names for the republished vLLM wheel on 3.10."""' \
        'import typing' \
        'import typing_extensions as _typing_extensions' \
        '' \
        'for _name in ("Never", "Required", "NotRequired", "Self", "assert_never"):' \
        '    if not hasattr(typing, _name):' \
        '        setattr(typing, _name, getattr(_typing_extensions, _name))' \
        > "$site/zz_typing_compat.py" \
    && printf '%s\n' 'import zz_typing_compat' > "$site/zz_typing_compat.pth"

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
