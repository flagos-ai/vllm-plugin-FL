# SPDX-License-Identifier: Apache-2.0
# docker build -f examples/whisper_c550/Dockerfile -t whisper-wc81a .
# docker run --rm --device /dev/mxcd --device /dev/dri --shm-size 16g \
#   --network host -v "$MODEL_PATH:/model:ro" whisper-wc81a --model-dir /model --gpu 0
FROM harbor.baai.ac.cn/flagrelease-public/metax-plugin-0.32.0@sha256:1e73934aa791993ed5a67e1fc30eae952813ce4c27ef67b6d38abac574b53e1b
ENV PATH=/opt/conda/bin:${PATH} PYTHONNOUSERSITE=1
WORKDIR /opt/whisper-fl
COPY pyproject.toml setup.py README.md LICENSE ./
COPY vllm_fl ./vllm_fl
COPY examples/whisper_c550 ./examples/whisper_c550
# Disable the incompatible optional decoder in the new image only.
RUN --mount=type=bind,source=.,target=/wheel-source \
    if [ -d /wheel-source/wheels ]; then \
        export PIP_NO_INDEX=1 PIP_FIND_LINKS=/wheel-source/wheels; \
    fi && python -m pip uninstall -y torchcodec && bash examples/whisper_c550/install.sh
ENV VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 PYTHONPATH=/opt/whisper-fl
ENTRYPOINT ["/opt/conda/bin/python", "/opt/whisper-fl/examples/whisper_c550/serve.py"]
CMD ["--help"]
