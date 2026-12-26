# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
ARG BUILD_BASE_IMAGE=vllm/vllm-openai:v0.36.0
FROM ${BUILD_BASE_IMAGE} AS builder
ARG PIP_INDEX_URL
ARG PIP_EXTRA_INDEX_URL
ARG MAX_JOBS=12
ARG TORCH_CUDA_ARCH_LIST="8.0;9.0"
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl zlib1g-dev libxml2-dev
COPY build-wheels.sh /tmp/
RUN bash /tmp/build-wheels.sh /wheels

FROM ${BUILD_BASE_IMAGE} AS base
ARG PIP_INDEX_URL
ARG PIP_EXTRA_INDEX_URL
WORKDIR /workspace
COPY install-runtime.sh /tmp/
RUN --mount=type=bind,from=builder,source=/wheels,target=/wheels \
    bash /tmp/install-runtime.sh /wheels
ENV PYTHONPATH=/opt/fl-runtime \
    GEMS_VENDOR=nvidia USE_FLAGGEMS=1 USE_FLAGTUNE=0 \
    FLAGCX_PATH=/opt/fl-runtime/flagcx \
    LD_LIBRARY_PATH=/opt/fl-runtime/flagcx/lib:/usr/local/lib/python3.14/dist-packages/nvidia/nccl/lib:${LD_LIBRARY_PATH}
ENTRYPOINT []

FROM base AS test
FROM base AS release

FROM base AS dev
RUN apt-get update && apt-get install -y --no-install-recommends git python-is-python3 && \
    python3 -m pip install --break-system-packages pytest pytest-cov pytest-timeout \
    pytest-xdist pytest-json-report ruff pre-commit

FROM dev AS ci
