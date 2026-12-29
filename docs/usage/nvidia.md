# NVIDIA deployment with vLLM 0.36.0

The plugin inherits the official CUDA platform, GPU worker and model runner.
Keep the CUDA extensions that ship with vLLM. The upstream V1 runner selector
has been removed. Eager and CUDA Graph execution are two modes of the same
native runner.

## Runtime

| Component | Tested build | Source revision and commit date |
|---|---|---|
| Base | `vllm/vllm-openai:v0.36.0`, CPython 3.14, Torch 2.14.0+cu132 | [vLLM v0.36.0](https://github.com/vllm-project/vllm/tree/v0.36.0) |
| FlagTree | 0.8.0, Triton 3.8.0 | [488322f](https://github.com/flagos-ai/FlagTree/commit/488322f7505f0241cb47832f90b50ceecdad43f8) (2026-12-07 UTC) |
| FlagGems | `5.6.0.dev0+gbc97c4f42` (derived from Git tags) | [bc97c4f](https://github.com/flagos-ai/FlagGems/commit/bc97c4f42c34327472d233561a4b5c3b924a5059) (2026-12-26 UTC) |
| FlagGems-vllm | 0.3.0.dev1 | [ced601d](https://github.com/flagos-ai/FlagGems-vllm/commit/ced601d4cd0f037aacb7019293571924070fc220) (2026-12-26 UTC) |
| FlagCX | 0.15.0rc1, NVIDIA adapter | [181edc2](https://github.com/flagos-ai/FlagCX/commit/181edc2747bc3f8460e49538a3b533f44e53c958) (2026-12-07 UTC) |

FlagTree supplies Triton under `/opt/fl-runtime`. The stock Triton files in
the base image remain intact. Check `triton.__file__` when debugging a
provider mismatch. The standalone FlagCX wheel supplies both the Torch
backend and the native communication library.

## Run the published image

The Harbor tag includes the short ID of the FlagGems commit from 2026-12-26 UTC.
The [Harbor repository](https://harbor.baai.ac.cn/harbor/projects/59/repositories/nvidia001-gems5.6.0.dev0.gbc97c4f-tree0.8.0-triton3.8.0-cx0.15.0rc1-plugin0.36.0.dev0-vllm0.36.0-cp314-pt214-x64-cu13.2.1/artifacts-tab) contains a ready-to-serve Linux x86-64
image built with the plugin from [112ff19](https://github.com/flagos-ai/vllm-plugin-FL/commit/112ff1907f0d8a408646b57f9e2150a9adf04b7e) (2026-12-27 UTC).
The [artifact metadata](https://harbor.baai.ac.cn/api/v2.0/projects/plugin/repositories/nvidia001-gems5.6.0.dev0.gbc97c4f-tree0.8.0-triton3.8.0-cx0.15.0rc1-plugin0.36.0.dev0-vllm0.36.0-cp314-pt214-x64-cu13.2.1/artifacts/202612271818) lists the registry digest. The image
includes `vllm-plugin-fl 0.36.0.dev0+g112ff19` (2026-12-27 UTC) and its serving dependencies.
The manifest SHA-256 is `b7a7939e5288355fe5853a234410269bfa531ca20a7917ff081cf2f10990ab22`.
For the updated FlagCX KV connector and IO tracing, install the checkout
as described [below](#test-a-local-checkout).
Supply a complete, trusted local checkpoint. No weights are bundled.

For two Hopper GPUs, set `MODEL_DIR` to the absolute path of the BF16
Qwen4-35B-A3B checkpoint. Use Docker with NVIDIA Container Toolkit.

```bash
# FlagGems commit dated 2026-12-26 UTC.
IMAGE='harbor.baai.ac.cn/plugin/nvidia001-gems5.6.0.dev0.gbc97c4f-tree0.8.0-triton3.8.0-cx0.15.0rc1-plugin0.36.0.dev0-vllm0.36.0-cp314-pt214-x64-cu13.2.1:202612271818'
docker pull "$IMAGE"
docker run --rm --gpus '"device=0,1"' --shm-size=32g \
  -p 127.0.0.1:8000:8000 -e HF_HUB_OFFLINE=1 \
  -e VLLM_FL_FLAGOS_BLACKLIST_APPEND=mul \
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
Omit `--enforce-eager` for CUDA Graph mode. Keep the appended
[`mul` exclusion](#nvidia-operator-exclusions) in both modes with this image.
Use a fresh cache for a new runtime. See below for multi-node and
model-specific options.

### Scope of the Qwen4 example

The example targets two H100 80 GB HBM3 GPUs, driver 580.126.20, CUDA
13.2.1 in the container and the BF16 checkpoint. These settings do not
apply automatically to Qwen3.6 or to other GPU sizes.

| Option | Effect for this run |
|---|---|
| TP 2 and `--trust-remote-code` | Shard weights over both GPUs and allow code from this trusted checkpoint. The default TP size is one. |
| Length 32768 and 128 sequences | Bound KV use and scheduling concurrency. The H20 cases specify 262144 tokens. The high-memory H100 serving default allows up to 1024 sequences. |
| Memory utilization 0.90 | Reserve more headroom for allocations outside the engine than the standard 0.92 setting. Recheck capacity after changing this fraction. |
| NVFP4 KV and FP8 indexer | Override automatic selection. The BF16 model normally uses BF16 KV and the NVIDIA QSA indexer resolves to BF16. Lower precision reduces storage and can affect token selection. Recheck accuracy. |
| Prefix caching and FlashInfer | Keep prefix reuse enabled. Disable FlashInfer autotuning explicitly to bound startup work independently of optimization level. Other providers may still tune. |
| Eager | Disable graph capture for bring-up. Remove the flag to exercise graph capture and replay, then check available KV memory again. |
| Image processor | Override the checkpoint's resize budgets with 2,359,296 and 16,777,216 **pixels per image**. These are areas. Larger images can consume more visual tokens and KV space. |
| Qwen4 parsers | Enable automatic tool choices and parse tool calls and reasoning separately. Match the parsers to the checkpoint and chat template. |

## NVIDIA CI

The workflow uses one device matrix and the existing unit, functional
and task-based E2E jobs. It targets the NVIDIA upgrade branch and uses the
[tagged Harbor image](../../.github/configs/nvidia.yml) with vLLM 0.36.0.
Before installing the checkout offline over the bundled wheel, setup requires
Python 3.11–3.14 and a non-prerelease vLLM with base version 0.36.0. The
editable plugin follows the checked-out commit. Record `git rev-parse HEAD`
and `python3 -m pip show vllm-plugin-fl` for each job. Differences in
the other listed package versions produce warnings. Missing dependencies, incorrect import paths or plugin entry
points, and an unavailable FlagCX backend still fail setup. The test extra
accepts the platform's preinstalled vLLM distribution. Install the tested
vLLM build first when setting up a new environment.

The H20 runner must have both complete checkpoints mounted under
`/data/models/Qwen/`, following the existing Qwen3.6 layout.

- `/data/models/Qwen/Qwen3.6-27B`
- `/data/models/Qwen/Qwen4-35B-A3B` (BF16)

H20 E2E jobs check GPU availability and run the standard `--check-models`
step. A missing model directory fails the job. CI never downloads weights
or writes to the shared model directory.

In PR and nightly runs, Qwen4-35B-A3B replaces Qwen3.6-35B-A3B in the same
five H20 TP2 cases. The H20 overrides in `tests/platforms/nvidia.yaml`
reuse the eager and graph cases from `tests/models/qwen3_6/`. The matrix
and test reports identify these cases as `qwen4`, and requests use
`Qwen4-35B-A3B`. The other five H20 cases use Qwen3.6-27B. The A100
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
uses the same Harbor tag as CI. The `dev`, `ci` and `test` targets clear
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

### Audio coverage on A100

The runtime has TorchCodec `0.17.0+cu132`. A WAV decode alone only checks
the decoder. The image lacks `av`, `scipy`, `soundfile` and `soxr`. To test
the model processor and generation, mount MiniCPM-O 4.5 at `/data/models/MiniCPM`
with the original audio fixtures available and run the existing TP4 case.

```bash
python3 tests/run.py --platform nvidia --device a100 --scope e2e \
  --task inference --model minicpm --case o45_tp4
```

Check all [three prompts](../../tests/models/minicpm/o45_tp4.yaml). Expect
`2` with no clip, `mary` and `lamb` with one clip, and `baseball`, `mary`
and `lamb` with two. Record any missing import before installing extras.
This gate still needs the checkpoint and four GPUs.

### Qwen4 expert parity and weight sources

The [expert parity test](../../tests/functional_tests/ops/test_nvidia_moe_parity.py)
uses synthetic weights and a per-token Torch reference. It covers BF16
and dynamic INT8 W8A8 in eager mode and graph replay. It needs no model files.

Both quantized model experiments started from the BF16 Qwen4-35B-A3B
checkpoint. [FlagOS-Compressor fef714c](https://github.com/flagos-ai/FlagOS-Compressor/tree/fef714c0102fb2ae85d7d60f87540f9dc44e6169) (2026-12-18 UTC)
searched 200 weight candidates using mean squared error without activation
calibration. W8A8 used per-output-channel INT8 weights with FP32 scales and
dynamic per-token INT8 activations. W4A8 used a separate local exporter
extension for packed INT4 groups of 128, BF16 scales and per-token FP8
activations on SM90 CUTLASS. The stock exporter rejects that combination.
The extension and checkpoints are outside this repository and image.

## Operator compatibility

- [FlagGems-vllm #2161](https://github.com/flagos-ai/FlagGems-vllm/issues/2161)
  affects pointwise block-pointer stores. NVIDIA selects strided stores
  when the block-pointer API is absent or uses aggregate pointers and the
  provider exposes that option. Revisit this fallback when the provider
  supports aggregate stores and passes the pointwise parity tests.
- [FlagGems #13061](https://github.com/flagos-ai/FlagGems/issues/13061)
  and [#13063](https://github.com/flagos-ai/FlagGems/issues/13063) affect
  registration and graph tracing. NVIDIA inference keeps the CUDA kernels
  and lets Torch handle Autograd dispatch.
- [FlagGems #13062](https://github.com/flagos-ai/FlagGems/issues/13062)
  and [FlagTree #2115](https://github.com/flagos-ai/FlagTree/issues/2115)
  affect E8M0 scale copies. The clone adapter copies raw bytes and restores the
  original dtype, preserving the requested memory format.

NVIDIA setup prints the resolved runtime manifest in the job log and
GitHub step summary. E2E artifacts include `test-results/logs/nvidia-runtime.json`.
Each package entry distinguishes an observed source commit (null when
unavailable) from the reference image pin. FlagTree provides the loaded
Triton module.

The pre-existing QSA cache hint workaround targets FlagTree Triton 3.6.
It stays inactive on the Triton 3.8 runtime described here.

Recheck these workarounds before changing the pinned sources. Keep the
[dispatch policy](../../vllm_fl/dispatch/config/nvidia.yaml) with the checkout
and check the worker logs for actual provider selection.

### NVIDIA operator exclusions

The opt-in Hopper policy retains the default NVIDIA exclusions, including
the strided BF16 top-k and mixed-device scalar safeguards.
Both NVIDIA policies leave `im2col` and out-of-place `mul` to ATen.
[FlagGems #13090](https://github.com/flagos-ai/FlagGems/issues/13090)
reports a CUDA Graph replay failure on Hopper with native matrix operations
and FlagGems multiplication. The `mul` exclusion is a temporary precaution.
The failing kernel has not been identified. The exclusion covers
`mul.Tensor` and `mul.Scalar` and leaves in-place `mul_` unchanged.

Install this checkout for the updated defaults. On the published
`202612271818` image with its bundled plugin, append `mul` to the default
policy before starting the server.

```bash
export VLLM_FL_FLAGOS_BLACKLIST_APPEND=mul
```

The registration test uses `im2col` to check the default policy, an
appended exclusion and a replacement list in fresh processes.

```bash
python3 -m pytest -q tests/unit_tests/worker/test_nvidia_worker.py -k nvidia_im2col_registration
```

Keep `im2col` and `mul` in any replacement list or custom policy.

### MiniMax-M3 index top-k

For [FlagTree #2116](https://github.com/flagos-ai/FlagTree/issues/2116),
set the environment in **each worker launcher before importing Triton**.
An old on-disk winner can survive an AABS change. Use a new directory per
worker and keep its path for the warm run.

```bash
export FLAGTREE_AABS=0
export TRITON_CACHE_DIR="$(mktemp -d)"
export TRITON_CACHE_AUTOTUNING=1
export TRITON_PRINT_AUTOTUNING=1
```

Run the affected index top-k shape in a fresh process. Check the selected
tile against the kernel constraint (`K > 16`), reject an all-infinite
timing table and compare the indices with the reference. Repeat in a new
process using the same directory without rerunning `mktemp`. Check the
result again when the cached configuration is loaded. After the upstream
fix merges, repeat both runs with AABS at its default and another empty
directory before retiring the workaround.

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
| [FlagGems #13090](https://github.com/flagos-ai/FlagGems/issues/13090) | Before restoring `mul`, verify actual FlagGems dispatch on both ranks and full graph replay with the affected Qwen4 BF16 TP2 workload on a corrected build. |
| [FlagTree #2116](https://github.com/flagos-ai/FlagTree/issues/2116) | If affected by the top-k compiler failure, set FLAGTREE_AABS=0 for that workload and use a fresh Triton cache. Verify cold and warm runs as described above. |

The NVIDIA worker imports the IO bridge at the dispatch boundary. The
NVIDIA registration patch runs only on the NVIDIA path before enabling
FlagGems. Keeping these helpers beside their callers avoids importing the
CUDA backend registry during plugin discovery. The shared MoE transform
`prepare_fused_routes` only prepares tensors. The CUDA capability checks
load their vLLM dependencies lazily.

For [disaggregated serving](../../examples/disaggregated_serving_xpyd/run_flagcx_connector.md),
validate KV page transfers separately from TP collectives. Only single-node
FlagCX KV transfer has been validated. Cross-node jobs in this revision use
NCCL for collectives. Multi-node FlagCX KV registration and asymmetric
TP/DCP transfer are outside the validated deployment scope.

NVIDIA uses vLLM's native extensible KV cache negotiation, sizing and graph
capture. The shared OOT worker declines extensible KV during negotiation
and uses a fixed-size cache.

For IO tracing,
each accepted call consumes its slot on input and keeps its matching
output even at a positive call limit. A zero limit means unlimited calls.

Keep provider selection and observed operator execution separate when
reporting results. An end-to-end pass alone cannot certify operator coverage.

## Appendix. Rebuild from the official vLLM image

This optional procedure builds a local serving image from the committed
`HEAD` and `vllm/vllm-openai:v0.36.0`. It requires a Linux x86-64 Docker
host with BuildKit, Git, network access to the upstream sources and enough
memory for an LLVM and CUDA build. Lower `MAX_JOBS` on smaller builders.
The recipe verifies the source archives and wheel transfers. Package indexes
and the plugin revision can change the resulting digest. CI always pulls
the published image directly. The source revisions and toolchain pins below
reproduce the published binary stack. The FlagTree build uses LLVM [5f07f818](https://github.com/llvm/llvm-project/commit/5f07f818b51b786b0a87b4e514882600ecba112f) (2026-08-17 UTC).
These are build inputs for this recipe. Runtime dispatch uses API checks.

The builder uses CMake below 4, Ninja and lit for native builds. CMake is
absent from the serving image. The pip install steps use the configured
Python package index. The published environment contained SQLAlchemy 2.0.59,
decorator 5.3.2, ModelScope 1.37.1, setuptools 80.10.2, setuptools-scm 9.2.2,
wheel 0.48.0, pybind11 3.1.0 and scikit-build-core 0.11.0. These observed
versions document the build helpers and runtime dependencies. The recipe
below allows pip to resolve compatible versions for several helpers.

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
# Match the tested compiler and source archives to the CUDA base image.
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

# A tag-aware checkout is required for setuptools-scm. Export only tracked
# source files so setuptools does not package extra Git-discovered objects.
unset SETUPTOOLS_SCM_PRETEND_VERSION SETUPTOOLS_SCM_PRETEND_VERSION_FOR_FLAG_GEMS
git clone --filter=blob:none --single-branch --branch master --no-checkout \
    https://github.com/flagos-ai/FlagGems.git FlagGems-git
# FlagGems commit dated 2026-12-26 UTC.
git -C FlagGems-git checkout --detach bc97c4f42c34327472d233561a4b5c3b924a5059
test "$(git -C FlagGems-git rev-parse --is-shallow-repository)" = false
derived=$(cd FlagGems-git && python3 -m setuptools_scm)
test -n "$derived"
mkdir FlagGems
git -C FlagGems-git archive --format=tar HEAD | tar -xf - -C FlagGems
# FlagGems-vllm commit dated 2026-12-26 UTC.
source_tree FlagGems-vllm ced601d4cd0f037aacb7019293571924070fc220 \
    748768b768b8a4ee33a87fc6588fe0ecdb9c1494623495bccfdde1c5d8f06799
# FlagGems has separate setuptools constraints. Use PEP 517 build isolation.
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_FLAG_GEMS="$derived" \
    python3 -m pip wheel --no-deps -w "$wheels" ./FlagGems
build_wheel ./FlagGems-vllm
build_wheel PyYAML==6.0.1

# FlagTree commit dated 2026-12-07 UTC.
source_tree FlagTree 488322f7505f0241cb47832f90b50ceecdad43f8 \
    faad573b89ab41a9758402991400f7f9f8108b4522812f5260155baefade26d5
# LLVM commit dated 2026-08-17 UTC.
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
# FlagCX commit dated 2026-12-07 UTC.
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
# The build has no mounted driver. Give CUDA compatibility libraries
# priority and use single-threaded BLAS only for this import probe.
# The serving image searches the compatibility directory last.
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

assert Path(triton.__file__).is_relative_to("/opt/fl-runtime/triton")
assert torch.distributed.is_backend_available("flagcx")
for name in ("vllm", "torch", "flagtree", "flagcx", "flag-gems", "flaggems-vllm"):
    print(name, version(name))
print("triton", triton.__version__)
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
