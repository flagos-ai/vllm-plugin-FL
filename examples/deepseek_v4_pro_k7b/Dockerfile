# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
# From the PR checkout root on each C550 host use bash examples/deepseek_v4_pro_k7b/build.sh
# or, with network access to the registries:
# docker build -f examples/deepseek_v4_pro_k7b/Dockerfile -t fl-deepseek-v4-pro:k7b .
# For authorized mirrors, set --build-arg FLAGOS_IMAGE=<repo>@<same digest>
# --build-arg COMPILER_IMAGE=<repo>@<same digest> or --build-arg METAX_IMAGE=<repo>@<same digest>.
# Only the operator and compiler packages listed in export_runtime.py cross stages.
ARG FLAGOS_IMAGE=harbor.baai.ac.cn/flagrelease-public/metax-plugin-0.32.0@sha256:1e73934aa791993ed5a67e1fc30eae952813ce4c27ef67b6d38abac574b53e1b
ARG COMPILER_IMAGE=harbor.baai.ac.cn/flagrelease-public/deepseekv4-flash-metax001-gems5.5.0-tree0.7.0-cxnone-plugin0.3.0-vllm0.24.0-sglangnone-sglangflnone-cp312-pt210-maca38-x64-3.8.1@sha256:70c61a83528977a4de8070a9a9bc20ea702ab08abaea52e8a894ea25688e6562
ARG METAX_IMAGE=cr.metax-tech.com/public-ai-release/maca/vllm-metax@sha256:96bbee871d4ea038b123276eacd65f77825b093b9255157938e0b1628e121f0b
# Use only the exported libraries. The model, runtime, torch and MACA SDK
# always come from the native 0.28/3.8 image below (vendor access required).
FROM ${FLAGOS_IMAGE} AS operators
WORKDIR /opt
COPY examples/deepseek_v4_pro_k7b/export_runtime.py /opt/export_runtime.py
RUN /opt/conda/bin/python -B /opt/export_runtime.py /opt/k7b-runtime --group operators

# This FlagTree build targets Ubuntu 22.04, matching the native image.
# The newer operator source image's libtriton.so needs GLIBC_2.38.
FROM ${COMPILER_IMAGE} AS compiler
WORKDIR /opt
COPY examples/deepseek_v4_pro_k7b/export_runtime.py /opt/export_runtime.py
RUN /opt/conda/bin/python -B /opt/export_runtime.py /opt/k7b-compiler --group compiler

FROM ${METAX_IMAGE}
COPY --from=operators /opt/k7b-runtime /opt/k7b-runtime
COPY --from=compiler /opt/k7b-compiler /opt/k7b-runtime
ENV PYTHONPATH=/opt/k7b-runtime PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
WORKDIR /opt/k7b-plugin
COPY LICENSE README.md setup.py pyproject.toml ./
COPY vllm_fl/ vllm_fl/
COPY examples/deepseek_v4_pro_metax.py examples/
COPY examples/deepseek_v4_pro_k7b/ examples/deepseek_v4_pro_k7b/
# No installation-time network access; build/ABI checks need no inference device.
RUN SETUPTOOLS_SCM_PRETEND_VERSION=0.4.0.dev0 python -m pip install --no-deps --no-index --no-build-isolation -e . \
    && python examples/deepseek_v4_pro_metax.py --mode k7b --prepare-only --profile short \
       --model /model --master-addr localhost --node-ip localhost --node-rank 0
ENTRYPOINT ["python", "examples/deepseek_v4_pro_metax.py", "--mode", "k7b", "--model", "/model"]
