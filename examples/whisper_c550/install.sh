#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run in a dedicated Python 3.12 C550 environment. PIP_NO_INDEX and
# PIP_FIND_LINKS may point pip to a pre-staged wheelhouse.
set -euo pipefail
cd "$(dirname "$0")/../.."
unset VLLM_VENDOR
export GEMS_VENDOR=metax VLLM_PLUGINS=fl
python - <<'PY'
from importlib.metadata import version
import sys
if sys.version_info[:2] != (3, 12):
    raise SystemExit("Use Python 3.12")
for name, expected in {"vllm":"0.32.0+empty", "torch":"2.10.0+metax3.9.0.8",
                       "flag_gems":"5.5.0.dev0+g63d484c8c.d20261106",
                       "flaggems_vllm":"0.3.0.dev1","flagtree":"0.7.0+metax.git14f6eb96",
                       "scipy":"1.16.0"}.items():
    actual=version(name)
    if actual != expected:
        raise SystemExit(f"{name} {actual} != {expected}. Use the pinned Dockerfile.")
PY
python -m pip install --no-deps --only-binary=:all: --no-cache-dir --require-hashes -r examples/whisper_c550/requirements.txt
python -m pip install --no-deps --no-build-isolation --force-reinstall .
python - <<'PY'
from importlib.metadata import entry_points
import av, soundfile, librosa, scipy, soxr, transformers
for group in ("vllm.platform_plugins", "vllm.general_plugins"):
    ep, = entry_points(group=group, name="fl")
    if not ep.value.startswith("vllm_fl:"):
        raise SystemExit(f"Unexpected plugin: {ep}")
print("Audio stack ready", av.__version__, soundfile.__version__, transformers.__version__)
PY
