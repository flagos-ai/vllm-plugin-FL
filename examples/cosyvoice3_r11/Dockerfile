# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
# Build from the plugin root with bash examples/cosyvoice3_r11/run.sh build.
FROM harbor.baai.ac.cn/flagos-inner-models-release/metax-for-vllm-plugin-fl-0.28@sha256:34dfb5c72b60cf0a7c2c1ff0d73c24cc8bc4314b3b0deb36c51306000d85b6f1
WORKDIR /opt/cv3-pr
ENV CV3_ENV=/opt/cv3-runtime MODEL_DIR=/model
COPY pyproject.toml setup.py LICENSE README.md ./
COPY vllm_fl/ vllm_fl/
COPY requirements/cosyvoice3-metax.txt requirements/
COPY examples/cosyvoice3_c550.py examples/cosyvoice3_c550_prepare.py examples/cosyvoice3_c550.sh examples/
COPY examples/cosyvoice3_r11/ examples/cosyvoice3_r11/
RUN bash examples/cosyvoice3_c550.sh setup && \
    PYTHONPATH=/opt/cv3-pr/examples "$CV3_ENV/venv/bin/python" -c 'from pathlib import Path; from cosyvoice3_c550_prepare import check_environment; check_environment(Path("/opt/cv3-runtime/CosyVoice"))'
ENTRYPOINT ["bash", "examples/cosyvoice3_c550.sh"]
CMD ["help"]
