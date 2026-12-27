# NVIDIA deployment with vLLM 0.36.0

The plugin inherits the official CUDA platform, GPU worker and model runner.
Keep the CUDA extensions that ship with vLLM. The upstream V1 runner selector
has been removed. Eager and CUDA Graph execution are two modes of the same
native runner.

## Runtime

| Component | Build input |
|---|---|
| Base | `vllm/vllm-openai:v0.36.0`, CPython 3.14, Torch 2.14.0+cu132 |
| FlagTree | [488322f](https://github.com/flagos-ai/FlagTree/tree/488322f7505f0241cb47832f90b50ceecdad43f8), Triton 3.8.0 |
| FlagGems | [bc97c4f](https://github.com/flagos-ai/FlagGems/tree/bc97c4f42c34327472d233561a4b5c3b924a5059), base package |
| FlagGems-vllm | [ced601d](https://github.com/flagos-ai/FlagGems-vllm/tree/ced601d4cd0f037aacb7019293571924070fc220), explicit inference kernels |
| FlagCX | [v0.15.0rc1](https://github.com/flagos-ai/FlagCX/tree/181edc2747bc3f8460e49538a3b533f44e53c958), NVIDIA adapter |

FlagTree supplies Triton under `/opt/fl-runtime`. The stock Triton files in
the base image remain intact. Check `triton.__file__` when debugging a
provider mismatch. The standalone FlagCX wheel supplies both the Torch
backend and the native communication library.

## Run the published image

The [Harbor repository](https://harbor.baai.ac.cn/harbor/projects/59/repositories/nvidia001-gems0.0.0.gbc97c4f-tree0.8.0-triton3.8.0-cx0.15.0rc1-plugin0.36.0.dev0-vllm0.36.0-cp314-pt214-x64-cu13.2.1/artifacts-tab) contains a ready-to-serve Linux x86-64
image built with the runtime from [eb690c0](https://github.com/cyber-pioneer/vllm-plugin-FL/commit/eb690c0789f5dd8380656ffd97885b6de26ea9e1).
The [artifact metadata](https://harbor.baai.ac.cn/api/v2.0/projects/plugin/repositories/nvidia001-gems0.0.0.gbc97c4f-tree0.8.0-triton3.8.0-cx0.15.0rc1-plugin0.36.0.dev0-vllm0.36.0-cp314-pt214-x64-cu13.2.1/artifacts/202612270915) lists the registry digest. The image
includes the plugin, its dependencies and the `vllm serve` entry point.
Supply a complete, trusted local checkpoint. No weights are bundled.

For two Hopper GPUs, set `MODEL_DIR` to the absolute path of the BF16
Qwen4-35B-A3B checkpoint. Use Docker with NVIDIA Container Toolkit.

```bash
IMAGE='harbor.baai.ac.cn/plugin/nvidia001-gems0.0.0.gbc97c4f-tree0.8.0-triton3.8.0-cx0.15.0rc1-plugin0.36.0.dev0-vllm0.36.0-cp314-pt214-x64-cu13.2.1:202612270915@sha256:f7059102176e4d17a03bfd11ab0ef28ffda1fb1c0bcc60ca49027fe30bd7c731'
docker pull "$IMAGE"
docker run --rm --gpus '"device=0,1"' --shm-size=32g \
  -p 127.0.0.1:8000:8000 -e HF_HUB_OFFLINE=1 \
  -v "${MODEL_DIR:?Set MODEL_DIR}:/models/Qwen4-35B-A3B:ro" \
  "$IMAGE" /models/Qwen4-35B-A3B --served-model-name Qwen4-35B-A3B \
  --host 0.0.0.0 --port 8000 --tensor-parallel-size 2 --max-model-len 32768 \
  --max-num-seqs 128 --gpu-memory-utilization 0.90 --trust-remote-code \
  --enable-prefix-caching --no-enable-flashinfer-autotune --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 --enable-auto-tool-choice \
  --mm-processor-kwargs '{"size":{"shortest_edge":2359296,"longest_edge":16777216}}' \
  --tool-call-parser qwen4 --reasoning-parser qwen4 --enforce-eager
```

Check `curl -f http://127.0.0.1:8000/health` after initial kernel compilation.
Omit `--enforce-eager` for CUDA Graph mode. Use a fresh cache for a new
runtime. For multi-node or model-specific options, see the notes below.

Mount the unquantized checkpoint at `/data/models/Qwen/Qwen4-35B-A3B` on the
NVIDIA H20 runner. With no local checkpoint, the E2E container downloads the
[pinned BF16 snapshot](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B)
to job-local scratch. Both mounted and downloaded files must pass the same
SHA-256 verification before model load. Allow about 126 GiB of
free space including workspace headroom. Missing or invalid weights fail
the job. The shared model directory is never populated by the workflow.
If the mount is missing, each task needs a separate download. Each job
uses at most two transfers at 24 MiB/s each. A shared, pre-provisioned
read-only checkpoint avoids repeating the download.

## NVIDIA CI

The workflow uses one device matrix and the existing unit, functional
and task-based E2E jobs. It targets the NVIDIA upgrade branch and uses the
[pinned Harbor image](../../.github/configs/nvidia.yml) with vLLM 0.36.0.
Setup installs only the checkout over the bundled wheel, offline. It verifies
package versions, the import path and entry points. Missing runtime files
fail setup immediately. The H20 job checks
its GPU assignment and verifies the Qwen4 checkpoint before calling the
standard model checker. These checks cover runner differences observed on
this branch. There is no separate model or compatibility job.

In PR and nightly runs, Qwen4-35B-A3B replaces Qwen3.6-35B-A3B in the same
five H20 TP2 cases. The other five H20 cases use Qwen3.6-27B. The A100
inventory remains unchanged.

| H20 task | Qwen3.6-27B | Qwen4-35B-A3B |
|---|---|---|
| Offline inference | Eager | Graph |
| Serving | Eager and graph | Eager and graph |
| Concurrent | Eager and graph | Eager and graph |

Both H20 models use a 262144-token context and streaming with a 1024-token
output limit. Each model and execution mode covers the 26 online text,
image and mixed requests across serving and concurrent tests.

## Test a local checkout

Run from the repository root with `MODELS_DIR` set to the absolute path of
the model directory. The [CUDA Dockerfile](../../docker/cuda/Dockerfile)
uses the same Harbor digest as CI. The `dev`, `ci` and `test` targets clear
the serving entry point for shell commands. The `release` target keeps the
published plugin and `vllm serve`. See the [appendix](#appendix-rebuild-from-the-official-vllm-image)
to build a new serving image from a specific commit.

```bash
bash docker/build.sh --platform cuda --target ci \
  --image-name vllm-fl-local --image-tag v0.36.0-cuda-ci

docker run --rm -it --gpus '"device=0,1"' --shm-size=32g \
  -p 127.0.0.1:8000:8000 \
  -v "$PWD:/workspace" -v "$MODELS_DIR:/models:ro" \
  -e VLLM_PLUGINS=fl vllm-fl-local:v0.36.0-cuda-ci bash
```

Inside the container, install the checkout with the same setup script as CI. Use a fresh process for each communication backend.

```bash
bash .github/scripts/nvidia/setup.sh
python3 - <<'PY'
import flagcx
import torch
import triton
from vllm.platforms import current_platform
print(triton.__version__, triton.__file__)
print(current_platform, current_platform.dist_backend)
assert torch.distributed.is_backend_available("flagcx")
PY

vllm serve /models/Qwen3.6-27B --served-model-name fl-model \
  --tensor-parallel-size 2 --max-model-len 32768 --port 8000
```

FlagCX is selected by `FLAGCX_PATH`, pointing to the package directory
containing `api.py` and `lib/libflagcx.so`. The plugin disables the FlashInfer
all-reduce/RMS fusion when this path is set to keep collectives on FlagCX.
For a native communication control, unset `FLAGCX_PATH` before starting the
process. A single rank cannot validate cross-rank collectives.

From a second terminal, check the service and submit a request.

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"fl-model","messages":[{"role":"user","content":"What is 2 + 2?"}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
```

## Validation

Run `python3 tests/run.py --platform nvidia --scope unit` for repository
coverage. The [adaptation gate](../../tools/adaptation-gate-cases) provides
the server launchers and request checks. Use separate ports, PID files and
result directories for eager and graph runs. For image-capable checkpoints,
run all three test files, including mixed concurrency. For text-only
checkpoints run both tests in `test_text.py`. Preserve the original output JSON
and server logs, including failed checks.

For CUDA Graph runs, use `--cudagraph-metrics` and inspect the capture summary
and runtime dispatch counts. For MTP, compare the pre-request and post-request
draft and acceptance counters in `/metrics`. The [Qwen4 H100 recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B?hardware=h100&variant=bf16)
uses three speculative tokens and shared indexing.

## Operator compatibility

- [FlagGems-vllm #2161](https://github.com/flagos-ai/FlagGems-vllm/issues/2161)
  affects pointwise block-pointer stores. The pinned NVIDIA provider uses
  its strided implementation with Triton 3.8.
- [FlagGems #13061](https://github.com/flagos-ai/FlagGems/issues/13061)
  and [#13063](https://github.com/flagos-ai/FlagGems/issues/13063) affect
  registration and graph tracing. NVIDIA inference keeps the CUDA kernels
  and lets Torch handle Autograd dispatch.
- [FlagGems #13062](https://github.com/flagos-ai/FlagGems/issues/13062)
  and [FlagTree #2115](https://github.com/flagos-ai/FlagTree/issues/2115)
  affect E8M0 scale copies. The clone adapter copies raw bytes and restores the
  original dtype, preserving the requested memory format.

Recheck these workarounds before changing the pinned sources. Keep the
[dispatch policy](../../vllm_fl/dispatch/config/nvidia.yaml) with the checkout
and check the worker logs for actual provider selection.

## Upgrading the CUDA integration

Keep the native worker responsible for model loading, KV ownership, graph
capture, scheduling inputs and sampling. Run the worker and dispatch tests
against the new wheel before the server gates. Recheck these boundaries on
each dependency update.

| Boundary | Selection and exit check |
| --- | --- |
| Native worker IO | Ordinary calls use the decorated upstream methods. Only active IO tracing replaces the outer inference context. Check the method signatures and decorator order in both the worker and runner. Disable tracing if the interface changes. |
| FlagCX | When selected, verify Torch backend registration before distributed initialization. Test collective capture, replay and shutdown. Do not retry a partially executed collective on another backend. |
| [FlagGems #13067](https://github.com/flagos-ai/FlagGems/issues/13067) | Both NVIDIA policies leave im2col to ATen. Before removing the entry, compare every autotune candidate against Torch with prefilled output buffers and rerun the affected model gates. Explicit whitelist or blacklist overrides replace the defaults. Use VLLM_FL_FLAGOS_BLACKLIST_APPEND for additive exclusions. |
| [FlagTree #2116](https://github.com/flagos-ai/FlagTree/issues/2116) | If affected by the top-k compiler failure, set FLAGTREE_AABS=0 for that workload and use a fresh Triton cache. Retest with a cold cache before removing the setting. |

Keep provider selection and observed operator execution separate when
reporting results. An end-to-end pass alone cannot certify operator coverage.

## Appendix. Rebuild from the official vLLM image

This optional procedure builds a local serving image from the committed
`HEAD` and `vllm/vllm-openai:v0.36.0`. It requires a Linux x86-64 Docker
host with BuildKit, Git, network access to the upstream sources and enough
memory for an LLVM and CUDA build. Lower `MAX_JOBS` on smaller builders.
The recipe verifies the source archives and wheel transfers. Package indexes
and the plugin revision can change the resulting digest. CI always pulls
the published image directly.

Run the following block in Bash at the repository root. It creates a private
build context containing only committed files and the build instructions.

```bash
(
set -euo pipefail
ctx=$(mktemp -d)
git archive --prefix=plugin/ HEAD | tar -xf - -C "$ctx"
cat > "$ctx/build-wheels.sh" <<'BUILD_WHEELS'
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
BUILD_WHEELS

cat > "$ctx/install-runtime.sh" <<'INSTALL_RUNTIME'
#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Keep the official Torch, CUDA libraries, vLLM and stock Triton files intact.
set -euo pipefail

wheels=$(realpath "${1:?wheel directory required}")
(cd "$wheels" && sha256sum --check SHA256SUMS)
export PIP_BREAK_SYSTEM_PACKAGES=1
python3 -m pip install 'sqlalchemy>=1.4.31,<2.1' pybind11 modelscope decorator \
    'setuptools>=78,<81' 'setuptools-scm>=8,<10' wheel scikit-build-core==0.11.0
# A private prefix avoids merging two incompatible triton/ package trees.
python3 -m pip install --no-deps --target /opt/fl-runtime "$wheels"/*.whl
# Importing vLLM loads the FlagCX Torch extension. A docker build has
# no mounted driver. Scope the base image's CUDA compatibility library
# and single-thread BLAS to this probe, never to the serving process.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    LD_LIBRARY_PATH="/usr/local/cuda/compat:${LD_LIBRARY_PATH:-}" \
    PYTHONPATH=/opt/fl-runtime python3 - <<'PY'
from importlib.metadata import version
from pathlib import Path
from importlib.util import find_spec

import torch
import flagcx
import triton

assert find_spec("vllm._C_stable_libtorch") is not None

assert version("vllm") == "0.36.0"
assert version("torch").split("+")[0] == "2.14.0"
assert version("flagtree") == "0.8.0"
assert triton.__version__ == "3.8.0"
assert Path(triton.__file__).is_relative_to("/opt/fl-runtime/triton")
assert torch.distributed.is_backend_available("flagcx")
assert version("flagcx") == "0.15.0rc1"
assert version("flag-gems") == "0.0.0+gbc97c4f42c34"
assert version("flaggems-vllm") == "0.3.0.dev1"
PY
INSTALL_RUNTIME

cat > "$ctx/Dockerfile" <<'DOCKERFILE'
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
ARG BUILD_BASE_IMAGE=vllm/vllm-openai:v0.36.0
FROM ${BUILD_BASE_IMAGE} AS builder
ARG PIP_INDEX_URL
ARG PIP_EXTRA_INDEX_URL
ARG MAX_JOBS=12
ARG TORCH_CUDA_ARCH_LIST="8.0;9.0"
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl zlib1g-dev libxml2-dev
COPY build-wheels.sh /tmp/
RUN bash /tmp/build-wheels.sh /wheels

COPY plugin/ /src/
ARG PLUGIN_VERSION
RUN SETUPTOOLS_SCM_PRETEND_VERSION="${PLUGIN_VERSION}" \
    python3 -m pip wheel --no-build-isolation --no-deps -w /plugin-wheels /src

FROM ${BUILD_BASE_IMAGE} AS base
ARG PIP_INDEX_URL
ARG PIP_EXTRA_INDEX_URL
WORKDIR /workspace
COPY install-runtime.sh /tmp/
RUN --mount=type=bind,from=builder,source=/wheels,target=/wheels \
    bash /tmp/install-runtime.sh /wheels
ENV PYTHONPATH=/opt/fl-runtime \
    VLLM_PLUGINS=fl GEMS_VENDOR=nvidia USE_FLAGGEMS=1 USE_FLAGTUNE=0 \
    FLAGCX_PATH=/opt/fl-runtime/flagcx \
    LD_LIBRARY_PATH=/opt/fl-runtime/flagcx/lib:/usr/local/lib/python3.14/dist-packages/nvidia/nccl/lib:${LD_LIBRARY_PATH}:/usr/local/cuda/compat
RUN --mount=type=bind,from=builder,source=/plugin-wheels,target=/plugin-wheels \
    apt-get update && apt-get install -y --no-install-recommends git python-is-python3 && \
    python3 -m pip install --break-system-packages pytest pytest-cov pytest-timeout \
        pytest-xdist pytest-json-report ruff && \
    python3 -m pip install --break-system-packages --no-deps /plugin-wheels/*.whl
ENTRYPOINT ["vllm", "serve"]
DOCKERFILE

DOCKER_BUILDKIT=1 docker build \
  --build-arg "MAX_JOBS=${MAX_JOBS:-12}" \
  --build-arg "PLUGIN_VERSION=0.36.0.dev0+g$(git rev-parse --short=12 HEAD)" \
  -t vllm-fl-local:v0.36.0-serve "$ctx"
)
```

To validate the result, set `IMAGE=vllm-fl-local:v0.36.0-serve` and repeat
the `docker run` and health check in [Run the published image](#run-the-published-image).
