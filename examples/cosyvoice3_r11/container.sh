#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
# Run in a fresh copy of the compiler stage base pinned in Dockerfile.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$repo"
export CV3_PUBLIC_RELEASE=1 CV3_ENV=/opt/cv3-runtime
export MODEL_DIR=${MODEL_DIR:-/model} GPU=${GPU:-0}
export PATH=/opt/conda/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
inputs=/opt/cv3-inputs
engine=/opt/cv3-engine
envpath="$inputs/FlagGems/src:$inputs/FlagGems-vllm/src:$repo:$engine"
case ${1:-help} in
    install) ;;
    prepare|verify|load|export|quality|retest|capture|single)
        test -f "$CV3_ENV/installed" || { echo 'Run container.sh install first' >&2; exit 1; }
        export PYTHONPATH="$envpath"
        if [[ $1 == single ]]; then
            shift
            export MACA_VISIBLE_DEVICES="$GPU" CUDA_VISIBLE_DEVICES="$GPU"
            export COSYVOICE_ROOT="$CV3_ENV/CosyVoice" HF_HUB_OFFLINE=1
            export PYTHONPATH="$COSYVOICE_ROOT:$COSYVOICE_ROOT/third_party/Matcha-TTS:$envpath"
            exec "$CV3_ENV/venv/bin/python" examples/cosyvoice3_c550.py --model-dir "$MODEL_DIR" --profile r11 "$@"
        fi
        exec bash examples/cosyvoice3_c550.sh "$@" ;;
    *) echo "Usage: $0 install|prepare|export|verify|load|single|retest|capture|quality"
       [[ ${1:-help} == help || $1 == --help ]]; exit ;;
esac
[[ -f /.dockerenv && -x /opt/conda/bin/python && ! -e $CV3_ENV && ! -e $inputs && ! -e $engine ]] ||
    { echo 'Use a fresh public MetaX Docker container' >&2; exit 1; }
unset PYTHONPATH VLLM_VENDOR
python - <<'PY'
from importlib.metadata import version
import sys
if sys.version_info[:3] != (3, 12, 11) or version("torch") != "2.10.0+metax3.8.2.2":
    raise SystemExit("Use the pinned MetaX 3.8.2.2 compiler base")
PY
echo "5e88a8bee5ade9caabda73170f3a1db0d899d2bd674be2d6a2756c6cbdd3e0f8  /root/.flagtree/metax/metaxTritonPlugin.so" | sha256sum -c -
mkdir "$CV3_ENV" "$inputs"
cat requirements/cosyvoice3-*.txt > "$inputs/overlay.txt"
# vLLM imports setuptools_rust during metadata generation even for the empty target.
cat >> "$inputs/overlay.txt" <<'BUILD'
semantic-version==2.10.0
setuptools-rust==1.12.0
setuptools==80.9.0
setuptools-scm==8.3.1
wheel==0.46.3
BUILD
python -B examples/cosyvoice3_r11/fetch.py "$inputs" --lock "$inputs/overlay.txt"
mv "$inputs/CosyVoice" "$CV3_ENV/CosyVoice"

# Build the Python-only upstream engine without replacing the hardware stack.
src="$inputs/vllm-0.28.0.tar.gz"
path=packages/22/39/096d88cfe34ee43a8b6e7c957d1ad6338fa5256474d6ff9a32008c6f8cd6/vllm-0.28.0.tar.gz
curl -fLsS --retry 3 --connect-timeout 20 "https://pypi.tuna.tsinghua.edu.cn/$path" -o "$src" ||
    curl -fLsS --retry 3 "https://files.pythonhosted.org/$path" -o "$src"
echo "ac96dd0ec5be9c13f2aa4bfb50498c4727110406f6e4980b58a4097e4d18634a  $src" | sha256sum -c -
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# Keep build backends out of both the base and the inference venv.
python -m pip install --no-deps --target "$inputs/build" \
    "$inputs"/downloads/{semantic_version,setuptools_rust,setuptools,setuptools_scm,wheel}-*.whl
PYTHONPATH="$inputs/build" VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.28.0+empty CARGO_NET_OFFLINE=true \
    python -m pip install --no-deps --no-build-isolation --target "$engine" "$src"
test -s "$engine/vllm-0.28.0+empty.dist-info/METADATA"
(
    cd "$inputs/FlagTree"
    export FLAGTREE_BACKEND=metax FLAGTREE_WHEEL_VERSION=0.7.0+metax
    export TRITON_OFFLINE_BUILD=1 TRITON_BUILD_PROTON=OFF USE_FLAGPRISM=OFF
    export LLVM_SYSPATH=/root/.flagtree/metax/metax-llvm19 JSON_SYSPATH=/root/.triton/json
    export MAX_JOBS=${MAX_JOBS:-32}
    python -m pip install --no-deps "$inputs"/downloads/pybind11-*.whl
    python -m pip wheel --no-deps --no-build-isolation . -w "$inputs/wheels"
)
PYTHONPATH="$envpath" bash examples/cosyvoice3_r11/install.sh "$inputs"
touch "$CV3_ENV/installed"
echo 'CosyVoice3 plugin installed'
