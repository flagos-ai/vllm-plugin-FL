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

The [builder](../../docker/cuda/build-wheels.sh) uses the LLVM archive and
build dependencies for the NVIDIA Triton 3.8 branch. The standalone FlagCX
wheel supplies the Torch backend and the native communication library. It is
independent of the FlagTree build option for the legacy wrapper.

The [installer](../../docker/cuda/install-runtime.sh) gives FlagTree its own
import prefix. The stock Triton files in the official image remain intact.
Check the loaded module path when debugging a provider mismatch. Both
distributions can be visible in package metadata.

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
pinned CUDA image with vLLM 0.36.0. Setup installs the checkout over the
bundled wheel and checks its import path and entry points. The H20 job checks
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

## Build from source

Use a Linux x86-64 host with NVIDIA Container Toolkit, a compatible driver,
and complete local checkpoints. Run from a checkout of this revision.

```bash
bash docker/build.sh --platform cuda --target ci \
  --image-name vllm-fl-local --image-tag v0.36.0-cuda-ci

docker run --rm -it --gpus '"device=0,1"' --shm-size=32g \
  -p 127.0.0.1:8000:8000 \
  -v "$PWD:/workspace" -v "$MODELS_DIR:/models:ro" \
  -e VLLM_PLUGINS=fl vllm-fl-local:v0.36.0-cuda-ci bash
```

Inside the container, install the checkout without asking pip to resolve a
different CUDA stack. Use a fresh process for each communication backend.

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
