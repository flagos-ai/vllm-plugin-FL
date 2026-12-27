# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Keep the digest in sync with .github/configs/nvidia.yml.
FROM harbor.baai.ac.cn/plugin/nvidia001-gems0.0.0.gbc97c4f-tree0.8.0-triton3.8.0-cx0.15.0rc1-plugin0.36.0.dev0-vllm0.36.0-cp314-pt214-x64-cu13.2.1:202612270915@sha256:f7059102176e4d17a03bfd11ab0ef28ffda1fb1c0bcc60ca49027fe30bd7c731 AS base
WORKDIR /workspace

# Install the checkout at job time. The release target keeps vllm serve.
FROM base AS dev
ENTRYPOINT []

FROM dev AS test
FROM dev AS ci
FROM base AS release
