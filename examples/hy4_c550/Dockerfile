# SPDX-License-Identifier: Apache-2.0

# From a clean PR checkout on a linux/amd64 build machine:
# docker build -f examples/hy4_c550/Dockerfile -t hy4-final .
# Offline RUN steps: bash examples/hy4_c550/sources.sh fetch hy4-sources
# docker build --network=none --no-cache -f examples/hy4_c550/Dockerfile -t hy4-final .
# Start one container per node via examples/hy4_c550/container.sh.
FROM harbor.baai.ac.cn/flagrelease-public/deepseekv4-flash-metax001-gems5.5.0-tree0.7.0-cxnone-plugin0.3.0-vllm0.24.0-sglangnone-sglangflnone-cp312-pt210-maca38-x64-3.8.1@sha256:70c61a83528977a4de8070a9a9bc20ea702ab08abaea52e8a894ea25688e6562
ENV PATH=/opt/conda/bin:${PATH} PYTHONNOUSERSITE=1
WORKDIR /opt/hy4-plugin
COPY examples/hy4_c550/build-flagcx.sh examples/hy4_c550/install.sh examples/hy4_c550/sources.sh examples/hy4_c550/
RUN --mount=type=bind,target=/checkout,readonly bash examples/hy4_c550/install.sh --providers /checkout/hy4-sources
COPY pyproject.toml setup.py LICENSE README.md ./
COPY vllm_fl/ vllm_fl/
COPY examples/hy4_c550_serve.sh examples/
COPY examples/hy4_c550/ examples/hy4_c550/
ENV FLAGCX_PATH=/opt/hy4-flagcx PYTHONPATH=/opt/hy4-plugin:/opt/hy4-operators/src:/opt/hy4-flagcx/src \
    LD_LIBRARY_PATH=/opt/hy4-flagcx/build/lib:${LD_LIBRARY_PATH} \
    XDG_CACHE_HOME=/tmp/hy4-cache TRITON_CACHE_DIR=/tmp/hy4-cache/triton VLLM_CACHE_ROOT=/tmp/hy4-cache/vllm \
    TORCHINDUCTOR_CACHE_DIR=/tmp/hy4-cache/inductor PYTHONDONTWRITEBYTECODE=1 \
    VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 GEMS_VENDOR=metax
RUN bash examples/hy4_c550/install.sh --plugin
ENTRYPOINT ["/bin/bash", "/opt/hy4-plugin/examples/hy4_c550/launch.sh"]
CMD []
