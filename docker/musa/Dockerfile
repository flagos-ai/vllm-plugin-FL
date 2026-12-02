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

# FlagOS Runtime 2.3.0 for Moore Threads: MUSA SDK 5.3.0, Python 3.12,
# torch 2.13.0 + torch_musa 2.13.0, FlagTree 0.7.0 (default compiler) and
# FlagGems 5.4.0.
# https://flagos-ai.github.io/release-info/zh-cn/runtime/mthreads-musa5.3.0/
ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-mthreads-musa5.3.0:2.3.0
ARG FLAGOS_MUSA_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-mthreads/simple

# ---------- base stage ----------
FROM ${BUILD_BASE_IMAGE} AS base

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

ARG VLLM_VERSION=0.32.0+flagos
ARG FLAGGEMS_VLLM_VERSION=0.3.0.dev20261126
ARG FLAGOS_MUSA_INDEX_URL

# /opt/triton carries the vendor Triton dist-info that lets pip resolve vLLM's
# triton requirement without downloading upstream triton. The runtime itself
# starts every shell with the default compiler (/opt/flagtree) on PYTHONPATH
# through BASH_ENV, so this override applies to pip only.
# Install FlagGems-vLLM
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --extra-index-url "${FLAGOS_MUSA_INDEX_URL}" \
        "flaggems-vllm==${FLAGGEMS_VLLM_VERSION}"

# Install vLLM. The FlagOS wheel pins its application dependencies
# (compressed-tensors, opencv-python-headless, xgrammar) to +flagos builds in
# the same index; it does not depend on torch/torch_musa, so the runtime stack
# stays untouched.
#
# Known gap: flagos-pypi-mthreads publishes xgrammar-0.2.8+flagos for cp310
# only, while this runtime is Python 3.12. The identical cp312 wheel
# (sha256 0bcc10d7c140918eee483099164b430cefc5b7f16a577cd24dbf3fbc77ae6ad8)
# is published by the other FlagOS vendor indexes but is not mirrored here, so
# this step cannot resolve vLLM's xgrammar pin yet. Do not add those indexes
# wholesale: they also carry a different vllm-0.32.0+flagos wheel that pip may
# prefer. Mirror only the cp312 xgrammar wheel into this index.
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --extra-index-url "${FLAGOS_MUSA_INDEX_URL}" \
        "vllm==${VLLM_VERSION}"

WORKDIR /workspace

# ---------- dev stage ----------
FROM base AS dev

# Test dependencies for the unit, functional, e2e and benchmark jobs. The
# runtime supplies torch, triton, FlagGems, numpy, PyYAML, pybind11 and ninja;
# the plugin itself is installed from the checkout by CI, not baked in.
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        pytest \
        "pytest-xdist>=3.0.0" \
        pytest-cov \
        pytest-timeout \
        pytest-metadata \
        pytest-json-report \
        decorator \
        "modelscope==1.35.3"

# ---------- test stage ----------
FROM base AS test

# Minimal SVT environment: inherits vLLM, FlagGems-vLLM and the runtime stack.

LABEL maintainer="FlagOS Contributors" \
      description="FlagOS vLLM-Plugin-FL environment with FlagGems"
