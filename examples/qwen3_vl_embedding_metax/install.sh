#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run inside the published vLLM 0.32.0 MetaX image, from a fresh checkout.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
cd "$here/../.."
export PATH=/opt/conda/bin:/flagos/bin:$PATH
unset VLLM_VENDOR
site="$PWD/.qwen-e1"
if [[ -e $site ]]; then
    echo "Already installed in $site. Use a new checkout to change revisions." >&2
    exit 2
fi
tmp=$(mktemp -d "$PWD/.qwen-install.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
pip=(python3 -m pip install --disable-pip-version-check --no-cache-dir --no-deps)
extra=()
if [[ -d /wheels ]]; then extra+=(--no-index --find-links /wheels); fi
"${pip[@]}" --target "$tmp" --only-binary=:all: --require-hashes \
    "${extra[@]}" -r "$here/requirements.txt"
"${pip[@]}" --target "$tmp" --no-index --no-build-isolation .
# Fail closed if the package build left out an operator or reused an old file.
python3 -B - "$tmp" <<'PY'
import sys
from pathlib import Path

for src in Path("vllm_fl").rglob("*.py"):
    if src.name != "_version.py" and (Path(sys.argv[1]) / src).read_bytes() != src.read_bytes():
        raise SystemExit(f"Installed plugin differs from {src}")
PY
mv "$tmp" "$site"
echo "Installed the FL plugin and Transformers into $site"
