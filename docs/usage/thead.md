# T-Head PPU Deployment Guide

This guide runs vLLM with the FL plugin on the T-Head ZW810E PPU.

## Software stack

The current ZW810E CI image extends FlagOS Runtime 2.3.0 for PPU 2.2.1.
The image build and the CI setup script each pin part of the stack.

| Component | Current CI image or setup |
|---|---|
| Accelerator | T-Head PPU-ZW810E, with at least four devices visible to the job |
| Base runtime | FlagOS Runtime `2.3.0`, PPU SDK `2.2.1-184ee6` (CUDA compatibility SDK `13.0`) |
| Python | `3.12.13` |
| vLLM | `0.32.0+flagos` |
| PyTorch | `2.13.0+v0.2.0.ppu2.2.1` |
| FlagTree / active Triton | FlagTree `0.7.1+ppu3.6` supplies `triton.__version__ == "3.6.0"` from `/opt/flagtree`. The separately installed `triton==3.7.1+v0.1.0.ppu2.2.0` is the alternate compiler. |
| FlagCX | `0.14.1+ppu2.2.1`, the tensor-parallel collective backend |
| PPU communication libraries | PCCL `2.2.3`, with the vendor NCCL `2.27.3` compatibility wrapper under `/usr/local/pccl/nccl_wrapper` |
| FlagGems | `5.5.0.dev20261129` |
| FlagGems-vLLM | Image: `0.3.0.dev20261129`. CI setup installs source commit `b5c2c2249319277ccda4d41aa0f65164bd9b2a19` (wheel metadata `0.1.0`). |
| PPU FlashAttention | `flash-attn-3==3.0.0+v0.2.0.ppu2.2.1` |
| FL plugin | CI installs the checkout in editable mode in the runtime Python environment. |
| Model runner | CI sets `VLLM_USE_V2_MODEL_RUNNER=1` and `USE_FLAGTUNE=0`. |

See the [Dockerfile](../../docker/thead/Dockerfile) for the pinned image stack,
the [FlagOS Runtime release notes](https://github.com/flagos-ai/build-infra/blob/334571f5f8270348f9add2a09bfc68a7bd2a1bdc/runtime/thead-ppu2.2.1.md)
for the inherited Python packages, and the [setup script](../../.github/scripts/thead/setup.sh)
for checkout installation. The published image's OCI build history records the
SDK and PCCL builds. FlagCX uses the vendor PPU communication libraries for TP4.

## 1. Check the host and vendor runtime

Use the published ZW810E CI image. The
[functional CI log](https://github.com/flagos-ai/vllm-plugin-FL/actions/runs/46807345949/job/143209593441)
reports driver `1.3.2-d7f5a2`, PPU-SMI `1.31` and HGGC `13.3` for the
runner that passed the device smoke check and functional tests with this
image. Use that driver as the tested reference. For other driver versions,
check the vendor compatibility information for PPU SDK 2.2.1 and repeat
the device smoke check in section 4. Check device health and confirm that the
required cards are idle before starting the container.

```bash
export PPU_IMAGE="harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl:v0.32.0-thead-dev@sha256:acfc8263df1ddcac2bc907f5b11e3fe725bc7779480088a87624c26741f3c04b"
docker pull "$PPU_IMAGE"
docker version
uname -r
/usr/local/PPU_SDK/ppu-smi/bin/ppu-smi
ls -l /dev/alixpu /dev/alixpu_ctl /dev/alixpu_ppu*
```

Record driver and firmware details from the selected host when reproducing
a run.

## 2. Mount devices, source, and models

Run from the repository root on the PPU host. Use a writable checkout for
the editable plugin install. `WORK_DIR` holds results and logs, and
`MODEL_DIR` contains the model directories with their configuration and weights.

```bash
export REPO_DIR="$PWD"
export WORK_DIR=/data/thead-work
export MODEL_DIR=/data/models
# Example only: use the physical card IDs allocated to your job.
export CUDA_VISIBLE_DEVICES=0,1,2,3
mkdir -p "$WORK_DIR"

device_args=()
for device_node in /dev/alixpu /dev/alixpu_ctl /dev/alixpu_ppu*; do
    test -c "$device_node" || exit 1
    device_args+=(--device "$device_node:$device_node")
done

docker run -d --name vllm-fl-thead \
    --init --user root --shm-size 64g --ulimit memlock=-1 --ulimit stack=67108864 \
    "${device_args[@]}" --env CUDA_VISIBLE_DEVICES \
    -v "$WORK_DIR:/work" \
    -v "$REPO_DIR:/workspace/vllm-plugin-FL" \
    -v "$MODEL_DIR:/data/models:ro" \
    -w /workspace/vllm-plugin-FL \
    --entrypoint /bin/bash "$PPU_IMAGE" -c 'sleep infinity'

docker exec -it vllm-fl-thead bash
```

The device mounts grant access. `CUDA_VISIBLE_DEVICES` selects which
allocated cards the process sees. The service examples bind to container
loopback, so run the Gate client inside the same container.

## 3. Prepare the Python stack without replacing vendor packages

The image provides Python and the vendor dependencies under `/flagos`.
Source the [setup script](../../.github/scripts/thead/setup.sh) from the
checkout root in the shell that will start the service or run the tests.
This installs the pinned FlagGems-vLLM source and the current plugin checkout
into the runtime Python environment.

```bash
export VLLM_USE_V2_MODEL_RUNNER=1 USE_FLAGTUNE=0
export VLLM_ENGINE_ITERATION_TIMEOUT_S=72000 VLLM_RPC_TIMEOUT=72000000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200
source .github/scripts/thead/setup.sh
```

## 4. Select the runtime and free cards

Keep the visibility passed to Docker and use the same Python interpreter for
the smoke check and inference. The check requires at least four visible PPUs
and runs a tensor operation on the first logical device. Visible physical
devices are renumbered from zero inside the process.

```bash
bash .github/scripts/thead/check.sh
python --version
python -m pip show torch flagcx flag-gems flaggems-vllm vllm flash-attn-3
python -c 'import torch, triton; print("torch", torch.__version__, torch.__file__); print("triton", triton.__version__, triton.__file__)'
cat /usr/local/pccl/release.yaml
readlink -f /usr/local/pccl/lib/libpccl.so.2 "$NCCL_PATH"/lib/libnccl.so.2
```

The setup script creates fresh caches under `/tmp`. Keep compilation caches
on an executable filesystem and temporary multiprocessing sockets on a
local filesystem.

## 5. Start eager and graph services serially

For long runs, start a `tmux` session on the host before entering the
container. Run sections 3–4 and the service command in the same container
shell so the runtime settings and caches carry over.

```bash
export MODEL_PATH=/data/models/Qwen/Qwen3.6-27B
export SERVED_MODEL_NAME="$MODEL_PATH"
export PORT=8000
export GATE_DIR=/workspace/vllm-plugin-FL/tools/adaptation-gate-cases

python -I -B -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --host 127.0.0.1 --port "$PORT" \
    --tensor-parallel-size 4 --max-model-len 32768 \
    --gpu-memory-utilization 0.85 --max-num-seqs 8 \
    --safetensors-load-strategy prefetch \
    --allowed-local-media-path "$GATE_DIR/images" \
    --trust-remote-code --enforce-eager
```

Use eager mode for `Qwen3.6-27B` serving on this image while its TP4 graph
Adaptation Gate failure remains open. The
[recorded CI results](#current-image-ci) show which graph checks passed.
For a graph run with `/data/models/Qwen/Qwen3.6-35B-A3B`, stop your eager
service, confirm that its workers have exited and the selected cards are
idle, then remove `--enforce-eager` and add `--cudagraph-metrics`. Use the
capture settings in [thead.yaml](../../tests/platforms/thead.yaml) to match
the CI graph capture sizes. Run one service at a time on the selected cards.

Use `python -I -B -m vllm.entrypoints.cli.main`, including when the environment
inherits packages and has no `bin/vllm` console script. This vLLM source does not
provide a `python -m vllm` entry point.

The first startup/request can take minutes for kernel autotuning, compilation,
and graph capture. Follow logs and wait for `/v1/models`; model loading alone
is not readiness. Retain complete logs instead of truncating autotuning output.

## 6. Run unit tests and the original adaptation Gate

Stop model services before GPU unit tests. Select an idle card and run the
checked-in T-Head cache and attention tests through the same interpreter:

```bash
cd /workspace/vllm-plugin-FL
python -I -B -m pytest -o addopts= -p no:cacheprovider -ra \
    --basetemp=/tmp/thead-unit-tests \
    tests/unit_tests/dispatch/test_thead_cache.py \
    tests/unit_tests/dispatch/test_thead_attention.py
```

A missing PPU vendor wheel or a skipped GPU test is not an acceptance pass.

For each running service, use the
[adaptation Gate cases](../../tools/adaptation-gate-cases/README.md). Open a second shell in the same container and set
`MODEL_PATH`, `SERVED_MODEL_NAME`, and `PORT` to the service values. Use a different `RESULTS_DIR` for every model/mode. The original
pytest modules can be run directly with the active interpreter, including in
an environment without a local `pytest` executable:

```bash
cd /workspace/vllm-plugin-FL/tools/adaptation-gate-cases
export MODEL_PATH=/data/models/Qwen/Qwen3.6-27B
export SERVED_MODEL_NAME="$MODEL_PATH"
export PORT=8000
export BASE_URL="http://127.0.0.1:$PORT/v1"
export REQUEST_TIMEOUT=300
export RESULTS_DIR=/work/results/qwen27b-eager
curl --fail "$BASE_URL/models"

status=0
for test_file in test_text.py test_image.py test_mix_text_image.py; do
    python -I -B -m pytest -o addopts= -p no:cacheprovider -sv "$test_file" || status=1
done
# In a test runner script, finish with: exit "$status"
```

The packaged `run_test.sh` also waits for readiness and runs all three files;
use it when its `pytest` executable belongs to the intended environment.
Each model/mode sends 26 requests: 1 text, 8 concurrent text, 1 image,
8 concurrent image, and 8 mixed requests. It evaluates 260 response checks.
The workflow runs the shared Gate files without changing their prompts,
images, keyword checks, or thresholds. The detailed LLM introduction must
contain at least 256 characters and the required terms in order; the other
requests retain their exact answer/OCR checks. All ten checks must pass for
every response, including repetition, encoding, and control-character checks.

## CI configuration

The [T-Head runner configuration](../../.github/configs/thead.yml) selects the
ZW810E runner and the [published image](#1-check-the-host-and-vendor-runtime),
mounts the models at `/data/models`, and inherits the runner's
`CUDA_VISIBLE_DEVICES`. To exercise the CI test scopes locally, complete
sections 1–4 and run the following from the checkout root:

```bash
python tests/run.py --platform thead --device zw810e --scope unit
python tests/run.py --platform thead --device zw810e --scope functional
python tests/run.py --platform thead --device zw810e --scope e2e --stage pr
python tests/run.py --platform thead --device zw810e --scope benchmark --stage pr
```

### Build the CI image

```bash
bash docker/build.sh --platform thead --target ci \
  --image-name harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl \
  --image-tag v0.32.0-thead-dev
```

## Recorded acceptance

### Current image CI

These results use the image digest pinned in section 1 and plugin checkout
`40825016`. All cases run at TP4.

| Model | In-process inference | Eager Adaptation Gate | Graph Adaptation Gate |
|---|---|---|---|
| `Qwen3.6-27B` | [Eager and graph passed](https://github.com/flagos-ai/vllm-plugin-FL/actions/runs/46807345949/job/143215759879) | [5/5 passed](https://github.com/flagos-ai/vllm-plugin-FL/actions/runs/46807345949/job/143215761215) | [Startup failed; 5 setup errors](https://github.com/flagos-ai/vllm-plugin-FL/actions/runs/46807345949/job/143215760811) |
| `Qwen3.6-35B-A3B` | [Eager and graph passed](https://github.com/flagos-ai/vllm-plugin-FL/actions/runs/46807345949/job/143215759879) | [5/5 passed](https://github.com/flagos-ai/vllm-plugin-FL/actions/runs/46807345949/job/143215759802) | [5/5 passed](https://github.com/flagos-ai/vllm-plugin-FL/actions/runs/46807345949/job/143215761208) |

In the failed 27B Gate, TP rank 3 logged a Triton HGGC launch error during
service startup. The service never became ready, so all five scenarios errored
before sending requests. The in-process inference pass exercised a different
entry point. The [same image passed all four serving gates during hardware
acceptance](https://github.com/flagos-ai/vllm-plugin-FL/pull/844) with the
earlier plugin checkout `bf85868e`. Repeatability on checkout `40825016`
and the cause of the hosted startup failure are still unverified.

To retry the failing CI case, use checkout `40825016` with the pinned image
and an idle TP4 allocation, then complete sections 1–4 and run:

```bash
python tests/run.py --platform thead --device zw810e --scope e2e --stage pr \
    --task adaptation_gate --model qwen3_6 --case 27b_tp4_graph
```

### Earlier stacks

The vLLM 0.32 adaptation was accepted on the earlier `0.32.0+empty` stack
with the default V2 model runner. The unit scope passed (2/2), and all four
model Gate modes passed
(`Qwen3.6-27B` and `Qwen3.6-35B-A3B`, eager and graph, TP4), 5/5 Gate cases per
mode. The runner needs two adaptations that the platform now applies itself: the
V2 UVA buffers fall back to explicit device copies because this `+empty` build
has no mapped-host-memory op, and graph capture reuses the plugin's
device-agnostic context instead of the CUDA/Xpu communicator assertion.
`VLLM_USE_V2_MODEL_RUNNER=0` still selects the V1 `ModelRunnerFL`. The earlier
results below belong to the previous vLLM 0.28 runtime and are kept for
provenance only. The earlier CI run passed all 93 unit tests (43 shared
reference, 5 CPU cache, and 45 PPU cache/attention cases) and all four model Gate
modes.

That earlier runtime passed the serial TP4 matrix on 2026-10-09 with the
original shared Gate checks:

| Model | Eager requests | Graph requests |
|---|---:|---:|
| `Qwen3.8-27B` | 26/26 | 26/26 |
| `Qwen3.6-35B-A3B` | 26/26 | 26/26 |

All 104 requests and 1040 response checks passed. The available dense model was
`Qwen3.8-27B`; this result does not claim that the Gate's originally named
`Qwen3.6-27B` weights were tested. These are results for the stated software,
models, and TP4 configuration, not a blanket result for every PPU/model setup.

## Troubleshooting

- **Images produce wrong answers or repeated punctuation:** verify the image
  digest and the FlagGems package version in [Software stack](#software-stack).
  See [FlagGems #6894](https://github.com/flagos-ai/FlagGems/pull/6894)
  for the PPU split-KV combine fix.
- **Torch or Triton import changes after installation:** inspect actual module
  paths as well as distribution metadata. Preserve vendor Torch and verify that
  the imported Triton comes from `/opt/flagtree`.
- **Socket creation or multiprocessing startup fails on a mounted path:** set
  `TMPDIR=/tmp`, not a FUSE-backed workspace directory.
- **Cold compilation fails with `Resource temporarily unavailable` or a
  `log_file` `NameError`:** on the validated 176-CPU host, a container PID/thread
  limit of 512 made `ppu-llc` fail to create threads (`EAGAIN`). FlagTree's error
  handler then referenced an undefined `log_file`, hiding the compiler error.
  Removing that added limit restored the original nine-call D72 SDPA smoke
  test without changing package bytes or numerical tolerances. Size the thread
  budget for the host and concurrent compilation; the baseline does not impose
  a low PID limit. Keep the other container isolation settings. This diagnosis
  does not claim that FlagTree's error handler has been fixed.
- **GPU tests skip or attention imports fail:** verify device mounts, visibility,
  vendor SDK, and the PPU `flash_attn_3` package. Standard NVIDIA FA3 is not a
  substitute for the PPU implementation.
- **Out of memory:** inspect competing jobs first. Increase tensor parallelism
  only where the model supports it, or lower memory/sequence limits and record
  the new settings. Re-run both modes rather than presenting a changed setup as
  the TP4 acceptance result above.
