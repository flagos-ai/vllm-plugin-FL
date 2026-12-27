# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Pin the same Harbor digest as NVIDIA CI so CUDA extensions, Torch and
# FlagTree come from one tested binary stack across all four build targets.
# See docs/usage/nvidia.md for the dated source revisions and rebuild steps.
FROM harbor.baai.ac.cn/plugin/nvidia001-gems5.6.0.dev0.gbc97c4f-tree0.8.0-triton3.8.0-cx0.15.0rc1-plugin0.36.0.dev0-vllm0.36.0-cp314-pt214-x64-cu13.2.1:202612271818@sha256:b7a7939e5288355fe5853a234410269bfa531ca20a7917ff081cf2f10990ab22 AS base
WORKDIR /workspace

# Install the checkout at job time. The release target keeps vllm serve.
FROM base AS dev
ENTRYPOINT []

FROM dev AS test
FROM dev AS ci
FROM base AS release
