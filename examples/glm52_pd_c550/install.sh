#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run once, inside a new container. Do not replace the image's site-packages.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
role=${1:?Usage: install.sh ROLE PROFILE SOURCES}
profile=${2:?missing profile}
sources=$(cd "${3:?missing source archive directory}" && pwd -P)
case "$role" in p0|p1|d0|d1) ;; *) exit 2 ;; esac
case "$profile" in short|mid|long) ;; *) exit 2 ;; esac
root=/opt/glm52/runtime
py=/opt/conda/bin/python
old=/workspace/op007-source-old-flagtree.tar
[[ -f /.dockerenv && -x $py && -f $old && ! -e $root ]] || {
    echo "Use a new container made from the documented image." >&2
    exit 1
}
bash "$here/sources.sh" check "$sources"
echo "14de252352b26869992fad3af8a3413c88c667e67e3037482414bb59a61e4698  $old" | sha256sum -c -
"$py" -B - <<'PY'
import importlib.metadata as m
import sys

assert sys.version_info[:2] == (3, 12)
for key, release in {
    'vllm': '0.24.0+empty',
    'torch': '2.8.0+metax3.7.0.7',
    'mcoplib': '0.4.5+maca3.7.0.37.torch2.8',
    'transformers': '5.9.0',
}.items():
    actual = m.version(key)
    if actual != release:
        raise SystemExit(f"{key} {actual}, expected {release}")
PY
mkdir -p /opt/glm52
mkdir "$root"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
cd "$scratch"
mkdir gems cx
tar -xzf "$sources/gems.tar.gz" -C gems --no-same-owner --strip-components=1
tar -xzf "$sources/cx.tar.gz" -C cx --no-same-owner --strip-components=1
plugin=$("$py" -B "$here/assemble.py" "$sources/plugin.tar.gz" "$scratch/assembled" "$profile" "$role")

# The image ships the prior MetaX toolchain as a verified local tar.
# Isolate it so a host or a different model never sees the older compiler.
lib="$root/lib"
mkdir "$lib"
tar -xf "$old" -C "$lib" --no-same-owner --strip-components=5 \
    --wildcards 'opt/conda/lib/python3.12/site-packages/*'
(
    cd "$lib"
    sha256sum -c <<'SHA'
26fba9f96d62e1204b99465160ed85b18b77c21e8c47b31b58b417fa00f220a3  triton/_C/libtriton.so
1f9214103c4588199de09da910f60fb8dab3ae51dfc098f9f9bed3ec26a345cb  triton/_C/metaxTritonPlugin.so
801a51570d7230187ce20eb127544c10bea9fdb39707dc06aa4f52c44d03f35c  triton/runtime/jit.py
SHA
    # vLLM 0.24 imports the MiniMax M3 module during generic kernel warm-up.
    # Match the reference MetaX decorator only in this isolated toolchain.
    git apply --no-index --whitespace=error "$here/patches/glm52-flagtree.patch"
    echo "a982d33a3f7e606f8c3ac85fa910fbc898622fbd83d8914339e26203073d94a4  triton/runtime/jit.py" | sha256sum -c -
)
unset VLLM_VENDOR
# Both wheels are pure Python. The entry points and data files must be present.
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
install_pkg() {
    SETUPTOOLS_SCM_PRETEND_VERSION=$1 "$py" -m pip install \
        --no-index --no-deps --no-build-isolation --no-compile --no-cache-dir \
        --target "$lib" "$2"
}
install_pkg 0.0+gf89952b8a "$scratch/gems"
install_pkg 0.2.0+g4d4645b33 "$plugin"
cp -R "$plugin/vllm_fl/configs/moe" "$lib/vllm_fl/configs/"
# The API must match the P2P engine used by the plugin, not just an all-reduce build.
(
    cd cx
    echo "e6e4bdb2c0d0034100d861e132d5092a381cdab5764db7b2a3775b56efc1ff27  plugin/interservice/flagcx_wrapper.py" | sha256sum -c -
    install -Dm644 "$sources/json.hpp" third-party/json/single_include/nlohmann/json.hpp
    sdk=${MACA_PATH:-/opt/maca}
    make -s -j"${MAX_JOBS:-4}" USE_METAX=1 USE_BOOTSTRAP=1 COMPILE_KERNEL=0 \
        DEVICE_HOME="$sdk" CCL_HOME="${CCL_HOME:-$sdk}" \
        HOST_CXX_STANDARD=-std=c++17 HOST_CXXFLAGS=-O3 all
    install -Dm755 build/lib/libflagcx.so "$root/flagcx/build/lib/libflagcx.so"
    install -Dm644 plugin/interservice/flagcx_wrapper.py "$root/flagcx/plugin/interservice/flagcx_wrapper.py"
    install -Dm644 LICENSE "$root/flagcx/LICENSE"
)
cp -R "$here/pd" "$root/pd"
if [[ $profile == short && $role == d* ]]; then
    # The general-purpose image carries MCTlass but lacks the GLM W13 module.
    PATH="/opt/conda/bin:$PATH" MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=8.0 \
        "$py" -B "$here/swiglu/build.py" "$lib"
fi
PYTHONPATH="$root/flagcx:$lib" "$py" -B "$here/check_install.py" "$plugin/vllm_fl" "$role" "$profile"
printf '%s %s\n' "$role" "$profile" > "$root/installed"
echo "Installed GLM-5.2-PD $role $profile"
