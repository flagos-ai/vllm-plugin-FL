#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Run in a disposable vllm/vllm-openai:v0.36.0 builder.
set -euo pipefail

wheels=$(realpath -m "${1:?output directory required}")
mkdir -p "$wheels"
export MAX_JOBS=${MAX_JOBS:-12}
export CMAKE_BUILD_PARALLEL_LEVEL="$MAX_JOBS"
export PYTHON_CPU_COUNT="$MAX_JOBS"
export PIP_BREAK_SYSTEM_PACKAGES=1
python3 -m pip install 'setuptools>=78,<81' 'setuptools-scm>=8,<10' wheel \
    'cmake<4' ninja lit pybind11 scikit-build-core==0.11.0
cd "$(mktemp -d)"
fetch() {
    curl -fsSL --retry 4 "$1" -o "$2"
    echo "$3  $2" | sha256sum --check
}
source_tree() {
    fetch "https://codeload.github.com/flagos-ai/$1/tar.gz/$2" "$1.tgz" "$3"
    mkdir "$1"
    tar -xf "$1.tgz" --strip-components=1 -C "$1"
}
build_wheel() {
    python3 -m pip wheel --no-build-isolation --no-deps -w "$wheels" "$1"
}

source_tree FlagGems bc97c4f42c34327472d233561a4b5c3b924a5059 \
    e5b50fb283fecdfafa26a71738d6bb97b5d0bcec53172f8574a62aae8aa71747
source_tree FlagGems-vllm ced601d4cd0f037aacb7019293571924070fc220 \
    748768b768b8a4ee33a87fc6588fe0ecdb9c1494623495bccfdde1c5d8f06799
# FlagGems has separate setuptools constraints. Use PEP 517 build isolation.
SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+gbc97c4f42c34 \
    python3 -m pip wheel --no-deps -w "$wheels" ./FlagGems
build_wheel ./FlagGems-vllm
build_wheel PyYAML==6.0.1

source_tree FlagTree 488322f7505f0241cb47832f90b50ceecdad43f8 \
    faad573b89ab41a9758402991400f7f9f8108b4522812f5260155baefade26d5
llvm="llvm-5f07f818-ubuntu-x64-1"
deps=build-deps-triton_3.8.x-linux-x64.tar.gz
fetch "https://oaitriton.blob.core.windows.net/public/llvm-builds/$llvm.tar.gz" llvm.tar.gz \
    62dd9524eed689360882a7ae06132182b4a724ca5dfdca77667556fcef940022
fetch "https://baai-cp-web.ks3-cn-beijing.ksyuncs.com/trans/$deps" "$deps" \
    bb3a3316691dfacd417c4ec230efde6d7506f7757843da18f27163eacfd49706
tar -xf llvm.tar.gz
(
    unset FLAGTREE_BACKEND
    export LLVM_SYSPATH="$PWD/$llvm"
    export LLVM_INCLUDE_DIRS="$LLVM_SYSPATH/include" LLVM_LIBRARY_DIR="$LLVM_SYSPATH/lib"
    bash FlagTree/python/scripts/unpack_triton_build_deps.sh "$deps" <<< y
    # Build the independent communication wheel below.
    USE_FLAGCX=OFF build_wheel ./FlagTree
)

git clone --branch v0.15.0rc1 --depth 1 https://github.com/flagos-ai/FlagCX.git
test "$(git -C FlagCX rev-parse HEAD)" = 181edc2747bc3f8460e49538a3b533f44e53c958
git -C FlagCX submodule update --init third-party/json
nvidia=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia")')
export CCL_HOME="$PWD/nccl"
mkdir -p "$CCL_HOME/lib"
ln -s "$nvidia/nccl/include" "$CCL_HOME/include"
ln -s "$nvidia/nccl/lib/libnccl.so.2" "$CCL_HOME/lib/libnccl.so"
export LIBRARY_PATH="/usr/local/cuda/lib64/stubs:$CCL_HOME/lib"
export CPLUS_INCLUDE_PATH="$nvidia/cu13/include"
# Torch 2.14 only forward declares ProcessGroup in the headers included by
# backend_flagcx.cpp. Include the definition for that translation unit alone.
cat > torch-cxx <<'CXX'
#!/usr/bin/env bash
case " $* " in
    *backend_flagcx.cpp*) exec c++ -include torch/csrc/distributed/c10d/ProcessGroup.hpp "$@" ;;
    *) exec c++ "$@" ;;
esac
CXX
chmod +x torch-cxx
export CXX="$PWD/torch-cxx" FLAGCX_ADAPTOR=nvidia
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-"8.0;9.0"}
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_FLAGCX=0.15.0rc1
build_wheel ./FlagCX
(cd "$wheels" && sha256sum ./*.whl > SHA256SUMS)
