# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
# Build from the repository root with --build-arg FLAGOS_IMAGE=<authorized FlagOS 0.28 image>.
# Only the operator and compiler packages listed in export_runtime.py cross stages.
ARG FLAGOS_IMAGE
ARG METAX_IMAGE=cr.metax-tech.com/public-ai-release/maca/vllm-metax@sha256:96bbee871d4ea038b123276eacd65f77825b093b9255157938e0b1628e121f0b
FROM ${FLAGOS_IMAGE} AS operators
COPY examples/deepseek_v4_pro_k7b/export_runtime.py /opt/export_runtime.py
RUN python -B /opt/export_runtime.py /opt/k7b-runtime

FROM ${METAX_IMAGE}
COPY --from=operators /opt/k7b-runtime /opt/k7b-runtime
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
