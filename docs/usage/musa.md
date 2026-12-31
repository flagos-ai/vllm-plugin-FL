﻿# MUSA deployment

vLLM-Plugin-FL supports vLLM **0.32.0** on Moore Threads MUSA with the upstream
V2 model runner by default (as on NVIDIA), native MCCL communication and
piecewise MUSA graph capture. `VLLM_USE_V2_MODEL_RUNNER=0` selects the V1
`ModelRunnerFL` fallback.

## Runtime requirements

Use Linux with the MUSA driver and container runtime installed. The supported
runtime baseline is:

| Component | Version |
|---|---|
| Prebuilt image | `harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl:v0.32.0-musa-dev` |
| Base image | `harbor.baai.ac.cn/flagos-runtime/flagos-runtime-mthreads-musa5.2.0:2.3.0` |
| Python | 3.10 |
| PyTorch / TorchMUSA | 2.9.1+musa5.2.0 (`torch.version.musa` = `50200`) / 2.9.1 |
| TorchAda | `0.1.117` (from the base Runtime image) |
| MUSA SDK | 5.2.0 |
| vLLM | `0.32.0+flagos` |
| FlagGems | `5.5.0rc1.post20261216` |
| FlagGems-vllm | `0.3.0.dev20261203` |
| FlagTree | `0.7.0+mthreads3.6` (also provides Triton 3.6.0) |

The [CI configuration](../../.github/configs/musa.yml) pins the adapted image:

```text
harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl:v0.32.0-musa-dev
```

The image is published to the `flagos-dev` project and built with
`./docker/build.sh --platform musa --target dev` (or `--target ci`, which maps to
the same `dev` stage) on the FlagOS 2.3 runtime base
(`flagos-runtime-mthreads-musa5.2.0:2.3.0`). It contains the vendor runtime, the
`vllm==0.32.0+flagos` wheel, the test tooling, and pinned Python packages:
`flag_gems==5.5.0rc1.post20261216` from the `flagos-pypi-230` index, and
`flaggems-vllm==0.3.0.dev20261203` from `flagos-pypi-daily`. TorchAda stays at
the `0.1.117` vendored in the Runtime base image; do not downgrade it to
`0.1.54`, whose `torch.device` wrapper is not re-registered with
`torch.fx.graph` codegen and makes FX graphs with device constants fail with
`NameError: name 'device' is not defined`. Only the plugin itself is installed
from the checkout at job time by
[`.github/scripts/musa/setup.sh`](../../.github/scripts/musa/setup.sh)
(`pip install --no-build-isolation --no-deps -e .`).

The pinned FlagGems 5.5.0rc1 build carries the complete int64 index-offset fix
(FlagGems #4153) and runtime-device-aware `pin_memory` handling; earlier 5.4.0
and 5.5.0 daily builds failed on MUSA with the 35B-A3B index kernel illegal
memory access and the `pin_memory` "MUSA is not an accelerator" error.

The image provides the vendor runtime and the `vLLM 0.32.0+flagos` wheel. Preserve
its Torch, TorchMUSA and SDK packages when installing the plugin. Generic PyPI
Torch, CUDA wheels or a standalone Triton are not substitutes for this MUSA stack.

## Required dependencies and issue handling

**Use the image above that ships the pinned tuple; the corrected FlagGems and
FlagTree wheels are required parts of this tested runtime.** The issue links
below were recorded while adapting the 0.28.0 stack and are kept for lineage;
they were not re-verified individually on 0.32.0.

| Issue | Treatment in the pinned image | Action when following this guide |
|---|---|---|
| [FlagGems #6973](https://github.com/flagos-ai/FlagGems/issues/6973) | Device-selection corrections for pinning and shared attention. | Keep the supplied FlagGems wheel; no manual patch. |
| [FlagGems #7005](https://github.com/flagos-ai/FlagGems/issues/7005) | Propagate recognized fatal MUSA illegal-memory errors instead of treating them as recoverable tuning failures. | No extra setting or patch. If a native error occurs, stop that process; do not keep using its device context. |
| [FlagTree #1344](https://github.com/flagos-ai/FlagTree/issues/1344) | The optional-profiler OFF/OFF header guard is included in the prebuilt FlagTree wheel. | Relevant when building FlagTree from source, not a step needed to use this image. |
| [FlagTree #1346](https://github.com/flagos-ai/FlagTree/issues/1346) | The supplied FlagGems MUSA multidimensional multiplication path uses the tested BLOCK512 workaround. | Keep the supplied wheels. This is a workaround, not a confirmed compiler repair. |

Installing the current plugin does not apply these patches to another environment.
An unpatched upstream install or another dependency version needs separate
validation; an issue being closed does not make it interchangeable with these
wheels. This guide does not require rebuilding TorchMUSA, FlagTree or FlagGems.

## Prepare the host and model

The commands below run a single-card Qwen3-0.6B server. Host prerequisites are a
working MUSA driver/container runtime, Docker, Git, curl, registry pull access and
network access to GitHub. Downloading the example model also requires access to
Hugging Face. All paths supplied to Docker must be absolute.

Run on the **host**, choosing an idle card assigned to your job and a local model
directory:

```bash
set -euo pipefail
# Validated image (FlagOS Runtime 2.3.0 base + vLLM 0.32.0+flagos +
# FlagGems 5.5.0rc1.post20261216).
IMAGE=harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl:v0.32.0-musa-dev
MODEL_DIR="$HOME/models/Qwen3-0.6B"
SOURCE_DIR="$PWD/vllm-plugin-FL"
PHYSICAL_DEVICE=0  # Replace with the host card allocated to your job.

mthreads-gmi
docker pull "$IMAGE"
# This adaptation targets the 0.5.0-dev branch (vLLM 0.32.0).
git clone --depth 1 --branch 0.5.0-dev https://github.com/flagos-ai/vllm-plugin-FL.git "$SOURCE_DIR"
mkdir -p "$MODEL_DIR"
```

If the model is not already present, download it once with a CPU-only container.
This writes model assets, without changing the runtime image:

```bash
docker run --rm --runtime=runc \
  --env MTHREADS_VISIBLE_DEVICES= --env MUSA_VISIBLE_DEVICES= \
  --mount "type=bind,src=$MODEL_DIR,dst=/model" \
  --entrypoint /flagos/bin/python "$IMAGE" -I -B -c \
  'from huggingface_hub import snapshot_download; snapshot_download(repo_id="Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca", local_dir="/model")'
```

An existing model directory must contain its complete config, tokenizer and
weights; pointing to a cache parent or an empty directory is insufficient. The
following container mounts the model read-only and publishes the API only on the
host's loopback interface:

```bash
test -f "$MODEL_DIR/config.json"
test -f "$MODEL_DIR/model.safetensors"
docker run --rm -it \
  --runtime=mthreads --ipc=private --shm-size=64g \
  --env GEMS_VENDOR=mthreads --env VLLM_PLUGINS=fl \
  --env "MTHREADS_VISIBLE_DEVICES=$PHYSICAL_DEVICE" \
  --env MUSA_VISIBLE_DEVICES=0 --env MODEL_DIR=/model \
  --mount "type=bind,src=$SOURCE_DIR,dst=/workspace/vllm-plugin-FL" \
  --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly" \
  --workdir /workspace/vllm-plugin-FL \
  --publish 127.0.0.1:8000:8000 \
  --entrypoint bash "$IMAGE"
```

Set the physical allocation when creating the container; changing it in a running
container does not change which host devices are passed through. The environment
variables serve different layers:

| Variable | Purpose |
|---|---|
| `GEMS_VENDOR=mthreads` | Select the Mthreads backend in FlagGems. |
| `VLLM_PLUGINS=fl` | Enable the FL platform/model plugin in vLLM. |
| `MTHREADS_VISIBLE_DEVICES` | Give the Mthreads container runtime the allocated **host physical** card IDs. Never replace a job's allocation with `all`. |
| `MUSA_VISIBLE_DEVICES` | Limit the MUSA SDK/TorchMUSA logical device IDs inside the container. The single exposed card in this example is logical `0`, even when its host ID is different. |
| `VLLM_USE_V2_MODEL_RUNNER` | Optional. MUSA runs the upstream V2 runner by default, as on NVIDIA. The plugin binds the `torch.cuda` stream/event/graph/device-property APIs the V2 internals use to their `torch.musa` counterparts and takes the explicit-copy buffer path, because MUSA can pin host memory but cannot map it into the device address space. Set `0` to use the V1 `ModelRunnerFL` instead. The V2 kernel warmup needs extra temporary device memory, so keep `--gpu-memory-utilization` at or below `0.6`. |
| `USE_FLAGTUNE` | The plugin sets `USE_FLAGTUNE=0` on MUSA so FlagGems does not fetch the FlagTune cost-model bundle; set `VLLM_FL_MUSA_FLAGTUNE=1` to opt back in. |

CI inherits `MTHREADS_VISIBLE_DEVICES` from the runner. The runner must export its
allocated host GPU IDs before Docker starts and can set `MUSA_VISIBLE_DEVICES`
to restrict the logical devices inside the container. For a four-card deployment,
supply your assigned four host IDs,
set the logical mask to `0,1,2,3`, and use `--tensor-parallel-size 4` with a model
that supports that parallelism. `USE_FLAGGEMS=1` is unnecessary here because the
plugin enables FlagGems by default. `FLAGCX_PATH` is not required for native MCCL.

## Install the current plugin

Run **inside the container**, from the plugin checkout. Use the image's
interpreter for both installation and serving. Install the checkout editable so
fresh serving workers use this source tree:

```bash
set -euo pipefail
PYTHON=/flagos/bin/python
unset SETUPTOOLS_SCM_PRETEND_VERSION SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_PLUGIN_FL
env -u VLLM_VENDOR "$PYTHON" -m pip install \
  --no-deps --no-build-isolation -e .
```

The image ships the `flaggems-vllm` provider (`0.3.0.dev20261203`) and the pinned
FlagGems wheel; installing the plugin does not replace them. Do not install
generic PyPI Torch/CUDA packages or replace the image's dependencies.

Check the runtime before loading the model:

```bash
"$PYTHON" - <<'PY'
from importlib.metadata import version
import torch
import torch_musa
import triton
import vllm_fl
from vllm.platforms import current_platform

expected = {
    "vllm": "0.32.0+flagos",
    "flag-gems": "5.5.0rc1.post20261216",
    "flagtree": "0.7.0+mthreads3.6",
    "flaggems-vllm": "0.3.0.dev20261203",
}
for package, wanted in expected.items():
    assert version(package).startswith(wanted), (package, version(package))
assert torch.__version__.startswith("2.9.1"), torch.__version__
assert triton.__version__.startswith("3.6."), triton.__version__
assert torch.musa.is_available(), "Check the host driver and allocated devices"
assert torch.musa.device_count() == 1, "This example expects one exposed card"
assert current_platform.device_type == "musa", current_platform
print("MUSA runtime ready:", vllm_fl.__file__)
PY
```

The [CI setup script](../../.github/scripts/musa/setup.sh) only installs the
checked-out plugin; its test-reporting plugins are already in the `dev` image.
Running that script is not required for this deployment.

## Start the server and send a request

In the same **container shell**, run:

```bash
"$PYTHON" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_DIR" --served-model-name musa-smoke \
  --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 2048 \
  --host 0.0.0.0 --port 8000
```

For hybrid (GDN/Mamba) models keep `--mamba-cache-mode none` (the vLLM 0.32
default); `align` is not supported by the plugin runner on MUSA.

Wait for `Application startup complete` in the server log. The first start can
take longer while kernels compile and graphs capture. In a second **host shell**,
check readiness and request a completion:

```bash
curl --fail --show-error http://127.0.0.1:8000/health
curl --fail --show-error http://127.0.0.1:8000/v1/chat/completions \
  --header 'Content-Type: application/json' \
  --data '{"model":"musa-smoke","messages":[{"role":"user","content":"What is 2 + 2?"}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

Success means `/health` returns HTTP 200 and the completion JSON contains a
non-empty `choices[0].message.content`. Stop the server with Ctrl-C, then `exit`
the container shell; `--rm` removes this container. If port 8000 is occupied,
change the host side of `--publish` and the two curl URLs together.

MUSA runs the upstream V2 model runner by default and uses MCCL communication;
`VLLM_USE_V2_MODEL_RUNNER=0` selects the V1 `ModelRunnerFL`. The default
compiler adapter is FX/eager: Dynamo tracing, piecewise splitting and native
graph replay remain enabled. This setting is different from `--enforce-eager`,
which disables graph execution. Explicit Inductor selection remains experimental
for this stack.

Compiled inference with gradients disabled uses MUSA-specific RMSNorm, SiLU and
rotary operator boundaries. Their fake metadata and mutation schemas keep
Python device helpers outside the traced graph. Eager, gradient-enabled and
other-platform paths retain their own operator dispatch.

## Graph behavior and limitations

MUSA graph capture runs in PIECEWISE mode. torch_musa does not support
`musaStreamCaptureModeThreadLocal`, so FULL cudagraphs are rejected; requesting
`FULL` falls back to `PIECEWISE`. Capture and replay use `torch.musa.MUSAGraph`
directly. Captured inputs stay owned by the graph; output views are reconstructed
from storage and tensor metadata. Stable captured buffers replay. Calls with
replacement input allocations execute the original callable so mutations and
output aliases remain visible to the caller.

Two MUSA policies shape `CompilationConfig` before vLLM compiles:

- MCCL collectives (`_c10d_functional::*`) are appended to `splitting_ops`
  because `ProcessGroupMCCL` submits and polls them on its own stream, which is
  illegal while a graph is recording.
- The capture ladder is thinned to at most 10 sizes, ordered and unique, always
  keeping the largest batch size. The torch_musa graph pool is not shared across
  captures, so every captured size costs a full activation footprint (~2.4 GiB
  for a 27B model at TP4 with a 512-token batch); vLLM's default 51-size ladder
  needs more memory than the card has.

Capture, replay and eager execution failures propagate. A different TorchMUSA
version needs separate validation. The policies above define resource behavior;
they do not establish a latency or throughput guarantee.

## Known limitations

- FlagGems FlagTune is disabled by default (`USE_FLAGTUNE=0`): its cost-model
  bundle is fetched from a CDN that offline hosts cannot reach. FlagGems kernels
  and local Triton autotuning stay enabled; `VLLM_FL_MUSA_FLAGTUNE=1` opts back
  into the remote model.
- FlagCX is not available for MUSA; distributed runs use native MCCL (`mccl`).
  The FlagGems + FlagTree + FlagCX combined acceptance gate is therefore blocked
  for this platform and reported as such.
- The V2 runner is the default. Two runtime adaptations are installed for it
  and can be removed once torch_musa or upstream vLLM routes the V2 internals
  through the vendor device abstraction: the `torch.cuda` stream/event/graph/
  device-property APIs the V2 internals use are bound to their `torch.musa`
  counterparts, and UVA buffers take the explicit device-copy path because MUSA
  can pin host memory but cannot map it into the device address space.
  `VLLM_USE_V2_MODEL_RUNNER=0` still selects the V1 `ModelRunnerFL`; hybrid
  GDN/mamba models need `mamba_cache_mode=none` on that path.
- Torch profiler graph-capture traces (`profiler_config.capture_torch_profiler`,
  written under `capture_traces`) are V1-only on MUSA: the default upstream V2
  `GPUModelRunner.capture_model()` does not create a Torch profiler. Use
  `VLLM_USE_V2_MODEL_RUNNER=0` with the V1 `ModelRunnerFL` when capture traces
  are required. Online Torch profiler usage still maps
  `ProfilerActivity.CUDA` to MUSA/`PrivateUse1`.
- FULL cudagraph mode is unsupported; graph runs stay PIECEWISE.
- MoE `topk_softmax` is routed through the plugin dispatch (FlagGems/reference).
  The 0.32 `is_padding` mask is applied after the FL routing kernel when the
  native `_moe_C` implementation is absent; `e_score_correction_bias` is
  accepted but not applied, so MoE bias correction is not exercised on MUSA yet.
- MLA prefill runs on vLLM's dense PyTorch backend
  (`vendor/musa/mla_prefill.py`, reported as `MUSA_SDPA_MLA`) rather than
  `F.scaled_dot_product_attention`. torch_musa 2.9.1 rejects the MLA dimension
  pair (`qk_head_dim` 576 vs `v_head_dim` 512) with `MuDNNMathSDPAFwd ... failed`;
  the dense path materialises the score matrix and accepts arbitrary dimension
  pairs. MLA decode keeps using upstream `TRITON_MLA`.

## CI coverage

The `v0.32.0-musa-dev` image referenced by the CI configuration is built with
`./docker/build.sh --platform musa --target dev` (or `--target ci`) on the
FlagOS 2.3 runtime (`flagos-runtime-mthreads-musa5.2.0:2.3.0`) and pushed to the
`flagos-dev` project. It pins `vllm==0.32.0+flagos`,
`flag_gems==5.5.0rc1.post20261216`, and `flaggems-vllm==0.3.0.dev20261203`; it
keeps the Runtime base image's TorchAda `0.1.117`. The 0.32.0 adaptation was
verified on that runtime with the plugin installed editable, using
`tools/adaptation-gate-cases/run_serve_graph.sh` / `run_serve_eager.sh` followed
by `run_test.sh` for Qwen3.6-27B and Qwen3.6-35B-A3B in both eager and graph
modes. On this runtime the four gate groups finish with `GATE_TEST_RC=0`
(5/5 request-level scenarios each), MLA unit tests pass
(`test_musa_mla_prefill.py`, 8 cases), and DeepSeek-V2-Lite returns identical
greedy token ids in eager and PIECEWISE graph mode.

MUSA uses the repository's
[shared platform workflow](../../.github/workflows/_platform_test.yml) for a
combined unit/functional job, E2E inference and serving, and benchmark smoke. The
[platform test configuration](../../tests/platforms/musa.yaml) currently lists
four inference and four serving cases for PR validation (27B and 35B-A3B in eager
and graph modes, TP4). Nightly adds the two 0.6B smoke cases, the same four
27B/35B modes and two concurrent cases; MUSA E2E cases run serially to avoid
overlapping MCCL group initialization.

Use the repository's `ci.yml` platform selection. Runner labels and device
environment settings come from the
[CI configuration](../../.github/configs/musa.yml); model cases and test settings
come from the platform test configuration. Keep the original model checks,
capture sizes, memory budgets and timeouts when validating changes. Graph cases
must also leave graph-execution evidence (PIECEWISE capture logs from the V2
runner); a pass produced with `enforce_eager` or a silent fallback to eager is
not a graph pass. Consult the
actual CI run for its source, platform results and conditional skips.

Installation checks or CPU tests alone do not establish device-kernel,
multimodal-model, native ABI or performance acceptance.

## Adaptation notes

Durable behavior introduced by the 0.32.0 adaptation. Per-run acceptance
records (dates, hosts, image digests, case counts) are kept in the PR record,
not here.

- vLLM 0.32 API drift: the runner passes the Mamba state-copy mapping returned
  by `get_mamba_state_copy_funcs`; MoE `topk_softmax` is redirected to the
  plugin dispatch through the `vllm._custom_ops` leaf module.
- `DeviceConfig` keeps a device with no index, so every TP rank binds to its
  own card; the compatibility fallback handles both `auto` and `musa` device
  strings.
- The CI platform configuration lowers `gpu_memory_utilization` to 0.6 for the
  V2 warmup, and `.github/scripts/musa/setup.sh` only installs the checked-out
  plugin; the dependency tuple (vLLM 0.32.0+flagos, FlagGems
  5.5.0rc1.post20261216, FlagTree 0.7, Triton 3.6, torch 2.9) is fixed by the
  image build.
- MLA support lives entirely in the vendor package:
  `PlatformFL.get_mla_prefill_backend_cls` returns `MUSA_SDPA_MLA`, and
  `_C_cache_ops::concat_and_cache_mla` is registered for `PrivateUse1`,
  skipping padding slots (`slot_mapping == -1`) like the upstream kernels.
