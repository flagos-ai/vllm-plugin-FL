#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the ctypes provider for HY4 TP8 all-gather without a torch backend.
# Requires GNU make, g++, binutils, curl, Python 3 and the MACA/MCCL SDK.
set -euo pipefail
prefix=${1:-/opt/hy4-flagcx}
[[ $prefix = /* && $prefix != / && $# -le 1 ]] || exit 2
commit=44c8d78b5942579f4b8af1431df2707d34567eea
json_commit=a0e9fb1e638cfbb5b8b556b7c51eaa81977bad48
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
cd "$scratch"
curl -fsSL --retry 3 "https://codeload.github.com/flagos-ai/FlagCX/tar.gz/$commit" -o src.tgz
# The release archive omits the third-party/json gitlink. Pin the same header.
curl -fsSL --retry 3 "https://raw.githubusercontent.com/nlohmann/json/$json_commit/single_include/nlohmann/json.hpp" -o json.hpp
sha256sum -c <<'DIGESTS'
cf9757000cda1ab733bc636e3aa2a494c98a9421daeda7e71faed14d63ad935a  src.tgz
44b4cba46af923a0f00bef52b6291d7d2ea37f32f5bafce4648a33e24c1ab874  json.hpp
DIGESTS
tar -xzf src.tgz --no-same-owner
cd "FlagCX-$commit"
echo '3d4568506f978558adf3030f7fb2bd699658daacd9fd472e63089918a41ec36d  src/flagcx/api.py' | sha256sum -c -
install -Dm644 ../json.hpp third-party/json/single_include/nlohmann/json.hpp
sdk=${MACA_PATH:-/opt/maca}
make -j"${MAX_JOBS:-3}" USE_METAX=1 USE_BOOTSTRAP=1 COMPILE_KERNEL=0 \
    DEVICE_HOME="$sdk" CCL_HOME="${CCL_HOME:-$sdk}" \
    HOST_CXX_STANDARD=-std=c++17 HOST_CXXFLAGS=-O3 all
# Check every mandatory ctypes symbol without initializing devices in docker build.
nm -D --defined-only build/lib/libflagcx.so > exports.txt
python3 -B - <<'PY'
import ast
from pathlib import Path

api = ast.parse(Path("src/flagcx/api.py").read_bytes())
library = next(node for node in api.body
               if isinstance(node, ast.ClassDef) and node.name == "FLAGCXLibrary")
exports = next(node.value.elts for node in library.body
               if isinstance(node, ast.Assign) and node.targets[0].id == "exported_functions")
required = {ast.literal_eval(node.args[0]) for node in exports}
symbols = {line.split()[-1].split("@")[0] for line in Path("exports.txt").read_text().splitlines() if line.strip()}
if required - symbols:
    raise SystemExit(f"Missing FlagCX symbols: {sorted(required - symbols)}")
PY
# Do not import upstream __init__.py: it requires the optional torch _C extension.
install -Dm755 build/lib/libflagcx.so "$prefix/build/lib/libflagcx.so"
install -Dm644 src/flagcx/api.py "$prefix/src/flagcx/api.py"
printf '%s\n' '# HY4 ctypes API only.' > "$prefix/src/flagcx/__init__.py"
install -Dm644 LICENSE "$prefix/LICENSE"
printf '%s\n' "$commit" > "$prefix/REVISION"
# Set FLAGCX_PATH=<prefix> and prepend <prefix>/src to PYTHONPATH at runtime.
