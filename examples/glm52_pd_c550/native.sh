#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rebuild the independent reference runtime inside Dockerfile.native.
# Use in the disposable Docker build stage only. The runtime kernels are
# unmodified vendor wheels. The build adjustment below targets the allocator.
set -euo pipefail
export PIP_DISABLE_PIP_VERSION_CHECK=1
test "$(command -v python)" = /opt/conda/bin/python
test "$(uname -m)" = x86_64
python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'
cd /opt/native
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
revision=0962c8735ffe4795800030680311410848512b82
curl -fsSL --proto '=https' --retry 3 "https://codeload.github.com/MetaX-MACA/vLLM-metax/tar.gz/$revision" -o vendor.tar.gz
echo '3a0794e6b54f2edab3eaf4edcaddc2a068018b8c1c2f21a22b4c7280a6351e48  vendor.tar.gz' | sha256sum -c -
wheel=triton-3.6.0+metax3.9.0.8-cp312-cp312-linux_x86_64.whl
curl -fsSL --proto '=https' --retry 3 "https://repos.metax-tech.com/r/maca-pypi/packages/triton/3.6.0+metax3.9.0.8/$wheel" -o "$wheel"
echo "b5d64d9fa09b4be34c49f03cb6faa29cb0c80f1a4a096fe154c151a5dc898e50  $wheel" | sha256sum -c -
# This explicit operator override is newer than the vendor plugin's default
# 0.4.14 pin. Keep it isolated and verify the loaded library in the device test.
ops=0.4.15+g71cf364.maca3.9.0.31.torch2.10
ops_wheel="mcoplib-${ops}-cp312-cp312-linux_x86_64.whl"
curl -fsSL --proto '=https' --retry 3 \
    "https://repos.metax-tech.com/r/maca-pypi/packages/mcoplib/$ops/$ops_wheel" -o "$ops_wheel"
echo "829e620903e1ffaacc54b21d544cad96e075d32e2ec37c06b4a06c338557612d  $ops_wheel" | sha256sum -c -
test ! -e /opt/native/site
python -m pip install --target /opt/native/site --no-deps --no-compile --no-cache-dir --no-index "$ops_wheel"
echo '005dbe6d84663bb8127d394a930289862ff3da64f416da711f89a35969086776  /opt/native/site/mcoplib/_C.abi3.so' | sha256sum -c -
python -m pip uninstall -y torchcodec vllm-plugin-fl flag-gems flaggems-vllm flagtree
python -m pip install --no-deps --no-cache-dir --no-index "$wheel"
python -m pip install --no-deps --no-cache-dir --require-hashes --only-binary=:all: -r /opt/native/requirements-native.txt
tar -xzf vendor.tar.gz
cd "vLLM-metax-$revision"
# With prebuilt mcoplib operators only the host-side allocator needs compiling.
# Avoid probing a CUDA compiler for this C++ target.
python - <<'PY'
from pathlib import Path
file = Path('CMakeLists.txt')
src = file.read_text()
pos = src.index('append_cmake_prefix_path("torch"')
file.write_text(src[:pos] + """
if(USE_MACA AND USE_PRECOMPILED_KERNEL)
  find_path(DRIVER_INCLUDE cuda.h REQUIRED
    HINTS "$ENV{CUDA_PATH}" "$ENV{CUCC_PATH}" "${MACA_PATH}/tools/cu-bridge"
    PATH_SUFFIXES include)
  find_library(DRIVER_SO NAMES cuda mxcuda REQUIRED
    HINTS "$ENV{CUDA_PATH}" "$ENV{CUCC_PATH}" "${MACA_PATH}"
    PATH_SUFFIXES lib lib64 lib/stubs lib64/stubs)
  Python_add_library(cumem_allocator MODULE USE_SABI 3.8 WITH_SOABI csrc/cumem_allocator.cpp)
  target_include_directories(cumem_allocator PRIVATE "${DRIVER_INCLUDE}"
    "${MACA_PATH}/include" "${MACA_PATH}/include/mcr")
  target_link_libraries(cumem_allocator PRIVATE "${DRIVER_SO}")
  install(TARGETS cumem_allocator LIBRARY DESTINATION vllm_metax COMPONENT cumem_allocator)
  return()
endif()
""" + src[pos:])
PY
ln -s "$(command -v cmake)" "$tmp/cmake_maca"
export PATH="$tmp:$PATH" USE_PRECOMPILED_KERNEL=1 MAX_JOBS=2
export SETUPTOOLS_SCM_PRETEND_VERSION=0.32.0+g0962c87
python -m pip install --no-deps --no-build-isolation --no-cache-dir --no-index .
cd /opt/native
export PYTHONPATH=/opt/native/site:/opt/vllm
python - <<'PY'
from importlib.metadata import version, entry_points, distribution
from importlib.util import find_spec
expected = {"mcoplib":"0.4.15+g71cf364.maca3.9.0.31.torch2.10",
            "torch":"2.10.0+metax3.9.0.8",
            "deep-gemm":"0.4.0+maca3.9.2.3",
            "mooncake-transfer-engine":"0.3.12+g00951c.d20261012.maca3.9.0.0",
            "triton":"3.6.0+metax3.9.0.8","vllm":"0.32.0+empty",
            "vllm-metax":"0.32.0+g0962c87.maca3.9.0.31.torch2.10.0","transformers":"5.19.0"}
for package, ref in expected.items():
    if version(package) != ref:
        raise RuntimeError((package, version(package), ref))
from pathlib import Path
if Path(distribution("mcoplib").locate_file("mcoplib/_C.abi3.so")).resolve() != Path("/opt/native/site/mcoplib/_C.abi3.so"):
    raise RuntimeError("The selected vendor operator package is shadowed")
if any(find_spec(k) for k in ("vllm_fl", "flag_gems", "flaggems_vllm", "flagtree")):
    raise RuntimeError("Expected a standalone MetaX installation")
if not entry_points(group="vllm.platform_plugins", name="metax"):
    raise RuntimeError("Missing MetaX platform")
print("Native reference environment:", expected)
PY
