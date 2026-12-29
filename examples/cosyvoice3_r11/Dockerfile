# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
# Build with bash examples/cosyvoice3_r11/run.sh build. This stage supplies
# the Python-only 0.28 engine. Keep MACA, torch and Triton together in the final image.
FROM harbor.baai.ac.cn/plugin/vllm-plugin-fl@sha256:6c14e547566814afb5fd2e60341b8adcb442f526de797c636e257e0ab105d067 AS engine
FROM harbor.baai.ac.cn/flagrelease-public/deepseekv4-flash-metax001-gems5.5.0-tree0.7.0-cxnone-plugin0.3.0-vllm0.24.0-sglangnone-sglangflnone-cp312-pt210-maca38-x64-3.8.1@sha256:70c61a83528977a4de8070a9a9bc20ea702ab08abaea52e8a894ea25688e6562
WORKDIR /opt/cv3-pr
ENV CV3_ENV=/opt/cv3-runtime MODEL_DIR=/model \
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/cv3-pr:/opt/cv3-engine \
    PATH=/opt/conda/bin:$PATH
COPY --from=engine /work/vllm-0.28.0-sdist/vllm/ /opt/cv3-engine/vllm/
COPY --from=engine /opt/conda/lib/python3.12/site-packages/vllm-0.28.0+empty.dist-info/ /opt/cv3-engine/vllm-0.28.0+empty.dist-info/
COPY pyproject.toml setup.py LICENSE README.md ./
COPY vllm_fl/ vllm_fl/
COPY requirements/cosyvoice3-*.txt requirements/
COPY examples/cosyvoice3_c550.py examples/cosyvoice3_c550_prepare.py examples/cosyvoice3_c550.sh examples/
COPY examples/cosyvoice3_r11/ examples/cosyvoice3_r11/
COPY public/CosyVoice/ /opt/cv3-runtime/CosyVoice/
COPY public/downloads/ /opt/cv3-inputs/downloads/
RUN bash examples/cosyvoice3_r11/install.sh /opt/cv3-inputs
ENTRYPOINT ["bash", "examples/cosyvoice3_c550.sh"]
CMD ["help"]
