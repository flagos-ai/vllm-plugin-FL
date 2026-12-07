# Enflame GCU Deployment Guide (S60 / L600)

Two runtime stacks are supported by the same plugin:

| Platform | SoC | Runtime | Worker | ViT attention |
|---|---|---|---|---|
| S60 | gcu300 | torch 2.13 + FlagGems + FlagGems-vllm + FlagTree (no triton/triton_gcu) | WorkerGCU | vendor FA / SDPA per platform |
| L600 | gcu400 | torch 2.13 + FlagGems + FlagGems-vllm + FlagTree (no triton/triton_gcu) | WorkerFL (V1) | FLASH_ATTN |

## S60 (gcu300) FlagTree deployment

Use this stack for S60. Do not install `triton` or `triton_gcu`; the FlagTree
wheel provides the `triton` namespace/backend (`triton.backends.enflame`).

| Component | Version |
|---|---|
| PyTorch / torch_gcu | `2.13.0+cpu` / `2.13.0+3.8.20261020` |
| FlagTree | `0.7.0+enflame` |
| FlashAttention | `2.7.2+torch.2.13.0.gcu.3.8.20261103` |
| FlagGems | `5.5.0.dev0` (includes the gcu300 `clone` registration) |
| FlagGems-vllm | `0.3.0.dev1` |
| vLLM | `0.32.0` |
| TOPS runtime / topsaten / ECCL | `1.5.20260929` / `3.8.20261118` / `3.5.4.8` |
| Validated container base | `artifact.enflame.cn/enflame_docker_images/ubuntu/test_2404_vllm:1.4.1` |
| Base image digest | `sha256:c74d1ac2d2bb2064aec4f45fc468df82960fcac531097db54ccf1de496bd30d9` |

Required environment for both modes:

```bash
export VLLM_PLUGINS=fl
export TOPS_VISIBLE_DEVICES=0,1
export TORCH_GCU_ENABLE_INT64_AND_UINT64=1
export ENABLE_I64_CHECK=0
export VLLM_FL_FLAGOS_BLACKLIST_APPEND=linear,mm
```

Common launch paths:

```bash
MODEL=/path/to/Qwen3.6-35B-A3B
IMAGES=/path/to/adaptation-gate-cases/images
```

### S60 eager

Use `--enforce-eager`; do not pass `--compilation-config`:

```bash
export TORCHGCU_INDUCTOR_ENABLE=1

vllm serve "$MODEL" \
  --served-model-name qwen \
  --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 2 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.9 \
  --allowed-local-media-path "$IMAGES" \
  --trust-remote-code \
  --enforce-eager
```

For 27B use `--gpu-memory-utilization 0.85`.

### S60 decode-only cudagraph

This captures and replays decode graphs; prefill remains eager:

```bash
export TORCHGCU_INDUCTOR_ENABLE=0
export MAX_NUM_SEQS=128

vllm serve "$MODEL" \
  --served-model-name qwen \
  --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 2 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.9 \
  --max-num-seqs 128 \
  --allowed-local-media-path "$IMAGES" \
  --trust-remote-code \
  --compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY"}'
```

Notes:

- `mode=NONE` disables torch.compile/Inductor; `TORCHGCU_INDUCTOR_ENABLE=0`
  keeps this path away from the gcu300 Inductor fallback.
- `MAX_NUM_SEQS=128` was used for the validated runs. The 27B run reported 242
  available Mamba cache blocks and failed at 256; keep the value within the
  blocks available for the target model/configuration.
- Validated on S60: 27B and 35B graph each 26/26; logs show real
  `Capturing CUDA graphs (FULL)`.
- FULL graph (prefill + decode) replay is not validated; keep
  `FULL_DECODE_ONLY` unless that path is separately verified.
- For 27B use `--gpu-memory-utilization 0.85`.

In another terminal, run the gate client from the checked-out plugin:

```bash
cd tools/adaptation-gate-cases
MODEL_PATH="$MODEL" PORT=8000 SERVED_MODEL_NAME=qwen ./run_test.sh
```

### S60 104-case gate matrix

The gate is four combinations of 26 requests. Use separate ports; start one
server at a time and stop it before the next combination. In terminal 2, run
the client with the matching model and port after the server is ready.

```bash
MODEL_27B=/path/to/Qwen3.6-27B
MODEL_35B=/path/to/Qwen3.6-35B-A3B
IMAGES=/path/to/adaptation-gate-cases/images
```

27B eager:

```bash
MODEL="$MODEL_27B" PORT=8000 GPU_UTIL=0.85
vllm serve "$MODEL" --served-model-name qwen --host 0.0.0.0 --port "$PORT" \
  --tensor-parallel-size 2 --max-model-len 32768 \
  --gpu-memory-utilization "$GPU_UTIL" \
  --allowed-local-media-path "$IMAGES" \
  --trust-remote-code --enforce-eager
```

27B decode-only cudagraph:

```bash
MODEL="$MODEL_27B" PORT=8001 GPU_UTIL=0.85
export TORCHGCU_INDUCTOR_ENABLE=0 MAX_NUM_SEQS=128
vllm serve "$MODEL" --served-model-name qwen --host 0.0.0.0 --port "$PORT" \
  --tensor-parallel-size 2 --max-model-len 32768 \
  --gpu-memory-utilization "$GPU_UTIL" --max-num-seqs 128 \
  --allowed-local-media-path "$IMAGES" \
  --trust-remote-code \
  --compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY"}'
```

35B eager:

```bash
MODEL="$MODEL_35B" PORT=8002 GPU_UTIL=0.9
vllm serve "$MODEL" --served-model-name qwen --host 0.0.0.0 --port "$PORT" \
  --tensor-parallel-size 2 --max-model-len 32768 \
  --gpu-memory-utilization "$GPU_UTIL" \
  --allowed-local-media-path "$IMAGES" \
  --trust-remote-code --enforce-eager
```

35B decode-only cudagraph:

```bash
MODEL="$MODEL_35B" PORT=8003 GPU_UTIL=0.9
export TORCHGCU_INDUCTOR_ENABLE=0 MAX_NUM_SEQS=128
vllm serve "$MODEL" --served-model-name qwen --host 0.0.0.0 --port "$PORT" \
  --tensor-parallel-size 2 --max-model-len 32768 \
  --gpu-memory-utilization "$GPU_UTIL" --max-num-seqs 128 \
  --allowed-local-media-path "$IMAGES" \
  --trust-remote-code \
  --compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY"}'
```

Client commands (one per combination):

```bash
cd tools/adaptation-gate-cases
MODEL_PATH="$MODEL_27B" PORT=8000 SERVED_MODEL_NAME=qwen ./run_test.sh
MODEL_PATH="$MODEL_27B" PORT=8001 SERVED_MODEL_NAME=qwen ./run_test.sh
MODEL_PATH="$MODEL_35B" PORT=8002 SERVED_MODEL_NAME=qwen ./run_test.sh
MODEL_PATH="$MODEL_35B" PORT=8003 SERVED_MODEL_NAME=qwen ./run_test.sh
```

Each `run_test.sh` writes five JSON files and must report 26/26; the four
combinations total 104 requests.

For the image build requirements, see the
[image recipe](../../docker/enflame/README.md).


This guide starts an OpenAI-compatible vLLM service on Enflame GCUs. Use the
versions in the platform section that matches the target hardware and install
the plugin from the revision you intend to deploy. The S60 TorchGCU 2.11 CI
image section below documents an earlier image; it is not the FlagTree stack
used for the current S60 104-case validation.

## S60 TorchGCU 2.11 CI image

| Component | Version or configuration |
|---|---|
| Prebuilt image | `harbor.baai.ac.cn/plugin/vllm-plugin-fl:v0.32.0-enflame-ci` |
| Image manifest | `sha256:732e3d505e89203215727189b0820dd601dc426c4b05092259bdabeec7c68b71` |
| Accelerator / host driver | Enflame S60 / `1.10.6` |
| vLLM | `0.32.0+empty` (`VLLM_TARGET_DEVICE=empty`) |
| Python | `3.12.8` |
| PyTorch | `2.11.0+cpu` with `torch-gcu==2.11.0+3.8.20260713` |
| FlagTree | `0.7.0+enflame3.6`, the Enflame-specific release |
| Triton GCU | `3.6.0+1.0.20260722`; FlagTree provides the `triton` Python namespace |
| FlagGems | `5.5.0.dev0` |
| TOPS SDK / TOPS ATen | `3.8.20260714` / `3.8.20260710` |
| FlagCX / ECCL | `0.13.0` / `3.7.1.2` |
| Preinstalled FlagGems-vllm | `0.3.0.dev1`; local wheel provenance, public source SHA unverified |
| OpenAI SDK / pandas | `3.28.0` / `3.0.6` |

The table below documents the earlier S60 TorchGCU 2.11 CI image; it is not the
FlagTree stack used for the 104-case S60 validation above. Its package metadata
records the following installation sources.
Wheel hashes identify installed artifacts; they do not identify public source commits.

| Component | Recorded source |
|---|---|
| TorchGCU | TOPS SDK bundle wheel; SHA256 `2796fc7c1a5188a5a1462679b61e6f24bf5536fdb21e5573a82a253c0239bd3e` |
| TOPS SDK / TOPS ATen / ECCL | Vendor Debian package metadata; source commits unavailable |
| FlagCX | Local `/sgl-workspace/FlagCX` directory; source commit unrecorded |
| FlagTree / Triton GCU | Installed wheel metadata confirms the versions above; public source commits unrecorded |
| FlagGems | Local `flag_gems-5.5.0.dev0` wheel; SHA256 `8bbc0a8fbf4840f5ef8fcf70ff86cdab11f0248e86e0db8ed1f7e969bdb6d5be` |
| FlagGems-vllm | Local `flaggems_vllm-0.3.0.dev1` wheel; SHA256 `8a6ad92b7dc09987f0460362a59fdbed4d6081e3476289e82e52264e8220b1ad` |
| vLLM | Editable `/workspace/gate-src/vllm` directory; installed version `0.32.0+empty`, source commit unrecorded |

The image retains older vLLM 0.28 OCI labels. Those labels cannot establish the
source revision of its installed 0.32 packages. The image recipe pins the official
vLLM source for a new build; the published image's missing source revisions still
need confirmation from its publisher before a source-reproducible rebuild can be claimed.

The `+cpu` PyTorch version is the vendor package's version string; execution
uses `torch_gcu` and the `gcu` device. Do not replace it with a generic PyTorch
wheel. Likewise, a generic FlagTree build or standalone upstream Triton wheel
is not interchangeable with this Enflame compiler stack.

Keep the plugin and its
[Enflame dispatch policy](../../vllm_fl/dispatch/config/enflame.yaml) on the same
revision. The policy selects the GCU attention backend and retains its tested
FlagGems exclusions. Build instructions and the rationale for the temporary
vendor adapters are in the [image recipe](../../docker/enflame/README.md).

## L600 (gcu400) FlagTree deployment

Use this stack for L600. Do not install `triton` or `triton_gcu`; the FlagTree
wheel provides the `triton` namespace/backend (`triton.backends.enflame`).

| Component | Version |
|---|---|
| PyTorch / torch_gcu | `2.13.0+cpu` / `2.13.0` |
| FlagTree | `0.7.0+enflame` |
| FlashAttention | `2.7.2+torch.2.13.0.gcu.4.0.20261102` |
| FlagGems | `5.5.0.dev1` (`FlagGems-enflame-1128-1749`) |
| FlagGems-vllm | `0.3.0.dev1` (`FlagGems-vllm-enflame-1128-1755`) |
| vLLM | `0.32.0` |
| Validation image | `harbor.baai.ac.cn/plugin/flaggem-vllm-plugin-fl-torch2.13.0-l600-flagtree:v1.0` |

L600 launch parameters:

| Item | L600 |
|---|---|
| Tensor parallel | 1 |
| Max model length | 32768 |
| Runner | `WorkerFL` / `ModelRunnerFL` (V1) |
| Eager GPU memory utilization | 0.85 |
| Graph GPU memory utilization / max num seqs | 0.65 / 512 |


Required environment:

```bash
export VLLM_PLUGINS=fl
export VLLM_USE_V2_MODEL_RUNNER=0
export TORCH_GCU_ENABLE_INT64_AND_UINT64=1
export ENABLE_I64_CHECK=0
export TORCHGCU_INDUCTOR_ENABLE=1
export VLLM_ALLREDUCE_USE_FLASHINFER=0
export TOPS_VISIBLE_DEVICES=0
```

Graph runs use `--gpu-memory-utilization 0.65 --max-num-seqs 512` on L600 to leave
headroom for kernel-module loads after CUDA-graph capture and to satisfy Mamba
cache blocks. Eager runs use `0.85`.

Relevant switches:

| Switch | Meaning |
|---|---|
| `VLLM_FL_GCU_KEEP_CUDAGRAPH_CAP=1` | keep the user capture cap; disable graph replay to avoid the known hybrid+MoE GDN-NaN compiled fallback |
| `VLLM_FL_GCU_BREAK_NORM_FUSION` | disable the opaque gcu300 gated-RMSNorm op when debugging |

Image startup:

```bash
docker run --rm --privileged --ipc=host \
  -v /home/pretrained_models:/home/pretrained_models:ro \
  harbor.baai.ac.cn/plugin/flaggem-vllm-plugin-fl-torch2.13.0-l600-flagtree:v1.0 \
  /opt/flagtree/run_gate.sh --no-wait --stamp customer
```

## 1. Check the host and choose devices

Run Docker commands on the S60 host. It needs the compatible Enflame driver,
Docker, and tmux. Check accelerator memory and process ownership before choosing
two available devices for tensor parallelism:

```bash
efsmi
docker version
tmux -V
```

The checked-in CI configuration uses devices `2,3`; those IDs are an example,
not a guarantee that they are free. Do not stop another user's service to make
room. The examples below run one model and execution mode at a time on two GCUs.

Start a unique tmux session before cloning, pulling the image, or running setup
and validation. Run the following host steps inside that session so an SSH
disconnect does not interrupt them:

```bash
tmux new-session -s "enflame-$(date -u +%Y%m%dT%H%M%SZ)-$$"
```

## 2. Prepare the checkout and models

Use a private checkout at the branch, tag, or commit you intend to deploy.
The example selects the vLLM 0.32 adaptation branch `0.5.0-dev`; before the
Enflame PR is merged, select its reviewed commit instead of assuming the target
branch contains the adaptation. Keep model weights on the host and mount them read-only. The native test YAMLs
expect the following two directories under `/data/models/Qwen` in the container:

```bash
git clone --branch 0.5.0-dev https://github.com/flagos-ai/vllm-plugin-FL.git
cd vllm-plugin-FL

export REPO_DIR="$PWD"
export MODEL_ROOT=/data/models/Qwen
export TOPS_VISIBLE_DEVICES=2,3  # Replace with the available device pair.

test -f "$MODEL_ROOT/Qwen3.6-27B/config.json"
test -f "$MODEL_ROOT/Qwen3.6-35B-A3B/config.json"
git rev-parse HEAD
```

`MODEL_ROOT` must point to the actual host directory containing complete model
weights, tokenizer files, and configuration. The commands do not download
missing models. Record the selected plugin commit with the validation results.

## 3. Pull the image and create a private container

The digest pins the dependency image even if its tag changes. Authenticate with
`docker login harbor.baai.ac.cn` only if required by your registry access.

```bash
export IMAGE=harbor.baai.ac.cn/plugin/vllm-plugin-fl:v0.32.0-enflame-ci@sha256:732e3d505e89203215727189b0820dd601dc426c4b05092259bdabeec7c68b71
docker pull "$IMAGE"
docker image inspect "$IMAGE" --format '{{json .RepoDigests}}'

export RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-$$"
export CONTAINER="vllm-fl-enflame-$RUN_ID"
export LOG_DIR="$PWD/enflame-logs/$RUN_ID"
mkdir -p "$LOG_DIR"

# Choose one of the four combinations in the table below.
export MODEL_NAME=Qwen3.6-27B
export MODE=eager
export PORT=8000

docker run --detach \
  --name "$CONTAINER" \
  --hostname vllm-plugin-fl \
  --privileged \
  --ipc=host \
  --ulimit nofile=65535:65535 \
  -p "$PORT:8000" \
  -v "$REPO_DIR:/workspace/vllm-plugin-FL" \
  -v "$MODEL_ROOT:/data/models/Qwen:ro" \
  -v "$LOG_DIR:/logs" \
  -e VLLM_PLUGINS=fl \
  -e TOPS_VISIBLE_DEVICES="$TOPS_VISIBLE_DEVICES" \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=99999 \
  -e TORCH_GCU_ENABLE_INT64_AND_UINT64=1 \
  -e ENABLE_I64_CHECK=0 \
  -e TORCHGCU_INDUCTOR_ENABLE=1 \
  -e MODEL_NAME="$MODEL_NAME" \
  -e MODE="$MODE" \
  --entrypoint /bin/bash \
  "$IMAGE" -lc 'exec sleep infinity'
```

The privileged container exposes the vendor devices, matching the existing S60
CI configuration. Keep Docker's private PID namespace: do not add `--pid=host`,
because the test runner performs process cleanup. The model mount uses the
container paths from the native YAMLs regardless of the host's storage location.

| Model | `MODEL_NAME` | `MODE` |
|---|---|---|
| Qwen3.6-27B eager | `Qwen3.6-27B` | `eager` |
| Qwen3.6-27B graph | `Qwen3.6-27B` | `graph` |
| Qwen3.6-35B-A3B eager | `Qwen3.6-35B-A3B` | `eager` |
| Qwen3.6-35B-A3B graph | `Qwen3.6-35B-A3B` | `graph` |

## 4. Verify and install the selected plugin

Continue in the tmux session created above and enter the private container:

```bash
docker exec -it "$CONTAINER" bash
```

Inside the container:

```bash
set -euo pipefail
cd /workspace/vllm-plugin-FL
bash .github/scripts/enflame/check.sh 2>&1 | tee /logs/check.log
bash .github/scripts/enflame/setup.sh 2>&1 | tee /logs/setup.log
```

`check.sh` requires at least two visible GCUs and creates a small GCU tensor.
The image supplies vLLM, flaggems-vllm, the vendor runtime, and test dependencies.
`setup.sh` installs `pytest-xdist>=3.0.0,<4` (and its dependencies) from the
configured public mirror, then reinstalls the selected plugin checkout with
`--no-build-isolation --no-deps -e .` and checks imports and device availability.
It preserves the image's runtime dependencies; setup still needs network access
for the test-tool installation.

Do not resolve runtime dependencies again with a generic `pip install -U`: a
dependency can overwrite FlagTree's Triton files while leaving its metadata
intact. The checkout's [compiler guard](../../docker/enflame/verify_compiler.py)
and [index_fill guard](../../docker/enflame/verify_index_fill.py) are available
for diagnosing the image stack.

## 5. Start and query the service

Continue inside the container. These examples use the native TP2 model settings
and the S60 overrides: `max_model_len=8192`, memory utilization `0.90`, and the
GCU collective path. Graph mode omits `--enforce-eager`.

```bash
case "$MODEL_NAME" in
  Qwen3.6-27B|Qwen3.6-35B-A3B) ;;
  *) echo "Unsupported example MODEL_NAME: $MODEL_NAME" >&2; exit 2 ;;
esac
mode_args=()
case "$MODE" in
  eager) mode_args+=(--enforce-eager) ;;
  graph) ;;
  *) echo "MODE must be eager or graph" >&2; exit 2 ;;
esac

vllm serve "/data/models/Qwen/$MODEL_NAME" \
  --served-model-name qwen \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 2 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 4096 \
  --compilation-config '{"custom_ops":["none","+SiluAndMul"],"cudagraph_capture_sizes":[1,2,4,8,16,32]}' \
  "${mode_args[@]}" 2>&1 | tee "/logs/$MODEL_NAME-$MODE-server.log"
```

These settings match the checked-in S60 inference configurations:

| Setting | Purpose |
|---|---|
| `gpu_memory_utilization=0.90` | Sets vLLM's device-memory budget; leaves room for runtime and compilation allocations. |
| `max_num_seqs=64` | Caps the number of sequences scheduled together. |
| `max_num_batched_tokens=4096` | Caps tokens processed in one scheduling iteration, including chunked prefill. |
| `custom_ops=["none","+SiluAndMul"]` | Disables optional custom-op paths globally, then enables `SiluAndMul` for this tested backend configuration. |
| `cudagraph_capture_sizes=[1,2,4,8,16,32]` | Bounds the graph batch sizes captured during startup; these sizes do not set the sequence limit. |

The observed graph-capture stack for the validated 27B configuration used
`vllm/v1/worker/gpu/model_runner.py`, the V2 runner path in vLLM 0.32.
This observation applies to that configuration; record the actual runner for each
new model or configuration rather than inferring it from an unset environment variable.

Cold-cache compilation and graph capture can take substantial time. The native
S60 inference jobs allow 120 minutes. Follow the service log and wait for startup to
finish before sending requests. In a second host terminal, use the host port
selected above (8000 in this example):

```bash
curl --fail http://127.0.0.1:8000/v1/models
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen",
    "messages": [{"role": "user", "content": "The capital of France is"}],
    "temperature": 0,
    "max_tokens": 256
  }'
```

Check the returned model name and response, and retain server errors if any.
Stop this example server with Ctrl-C in its tmux
session before using the same devices for another model, mode, or test.

## Limitations and troubleshooting

- **Device unavailable:** check `efsmi`, selected device ownership, the host
  driver, container device access, and `TOPS_VISIBLE_DEVICES`. Package import
  success alone does not establish GCU availability.
- **Compiler guard fails:** retain its output and recreate the container from
  the pinned image. Do not bypass the guard or install a generic Triton wheel.
- **Out of memory:** first check that the selected pair is available and that
  the S60 `0.90` budget is applied. Changing context length, concurrency,
  precision, or tensor parallelism requires separate validation of that new
  configuration.
- **Runner or speculative-decoding error:** Enflame does not force the runner environment variable. When unset, vLLM
  0.32 selects the runner from Triton availability and configuration; eligible
  configurations can select `GPUModelRunnerFLV2` automatically. Explicit `0`
  selects the V1 runner and `1` requests V2. Record the actual runner
  class from startup logs; a V1 result is not evidence for V2.
  Validate the selected runner and execution mode on hardware. Hybrid models with speculative decoding and
  `mamba_cache_mode=align` are rejected because the fused Mamba state-copy path
  does not yet translate its indirect pointers to GCU addresses. Other
  speculative/cache combinations still need their own hardware validation.
- **Other dependency versions or optional C++ operators:** the compatibility
  adapters target the fixed stack above. The Python FlagGems wheel does not
  establish coverage of the optional native C++ extension; see the
  [image recipe](../../docker/enflame/README.md) before changing that stack.

After saving results and confirming that this private container has no active
tests or service, stop it from the host with `docker stop "$CONTAINER"`. Keep
its logs and result files; do not stop a shared container or another task.
