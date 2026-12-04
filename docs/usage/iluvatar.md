# Iluvatar CoreX Deployment Guide

This guide starts an OpenAI-compatible vLLM inference service on Iluvatar CoreX
BI-V150 accelerators with the software stack validated by this repository. The
recommended path uses the prebuilt CI image so that vLLM, FlagTree, Triton, and
FlagGems stay on the tested versions.

## Validated software stack

| Component | Validated version or configuration |
|---|---|
| Prebuilt image | `harbor.baai.ac.cn/plugin/vllm-plugin-fl:v0.32.0-iluvatar-ci` |
| Image digest | `sha256:e400f2a5da8d3020f86a0129463223d637401f9c7b3c0a7157f1c7f199d7adc6` |
| Base image | `harbor.baai.ac.cn/plugin/vllm-plugin-fl:v0.28.0-iluvatar-ci` |
| Chip | Iluvatar CoreX BI-V150 |
| vLLM | `0.32.0+empty` (`VLLM_TARGET_DEVICE=empty`, no `vllm._C`) |
| Python | `3.12` (the image ships a `cp312` vLLM wheel) |
| PyTorch | `2.10.0+corex.4.5.0` |
| Driver | `4.5.0` |
| IX-ML | `4.4.0` |
| FlagTree | `0.7.0+iluvatar3.6`; provides the Triton runtime |
| Triton | `3.6.0` with the `iluvatar` backend; provided by FlagTree, no standalone `triton` package is expected |
| FlagGems | `5.5.0.dev0` |
| Dispatch policy | [`vllm_fl/dispatch/config/iluvatar.yaml`](../../vllm_fl/dispatch/config/iluvatar.yaml) |

The Iluvatar dispatch policy is loaded automatically from
[`vllm_fl/dispatch/config/iluvatar.yaml`](../../vllm_fl/dispatch/config/iluvatar.yaml).
It keeps `prefer: flagos` with the operator exclusions recorded in that file.
The listed operator routes use `vendor:iluvatar` and then `reference` as fallbacks. Keep
that file and the plugin source from the same revision; the policy is part of the
validated configuration.

The plugin also applies Iluvatar-specific compilation defaults in
[`vllm_fl/platform.py`](../../vllm_fl/platform.py) whenever
`vendor_name == "iluvatar"`:

- `cudagraph_mm_encoder = false` — the multimodal encoder does not use CUDA Graph
  capture, which is required for correct multi-image concurrency.
- `use_inductor_graph_partition = true` — compiled graph partitioning is enabled,
  which is required for text output to match eager mode.
- `fuse_rope_kvcache_cat_mla = false` — this RoPE/MLA fusion is not loaded on
  CoreX and must stay off while graph partitioning is active.

These three are applied at startup and do not have to be written by hand.

## 1. Check the host

The host needs an installed CoreX driver, the CoreX management tool, and Docker.
Docker lives on the **host**; the adapted container image used for development may
not contain a Docker CLI, so run every Docker command from the host.

```bash
ixsmi
docker version
```

`ixsmi` is the CoreX equivalent of `nvidia-smi`. On CoreX installations that only
expose the compatibility tool, `nvidia-smi` works as a fallback; if neither exists,
probe through PyTorch instead:

```bash
python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

Select a tensor-parallel size that matches the model and the number of visible
devices. The Qwen3.6 examples below use four BI-V150 devices with
`TP_SIZE=4`, and the validated configuration requires at least four devices.

## 2. Prepare the repository and model

Use the branch, tag, or commit that you intend to deploy. Keep the plugin
checkout, this guide, and the checked-in Iluvatar dispatch configuration on the
same revision.

```bash
git clone https://github.com/flagos-ai/vllm-plugin-FL.git
cd vllm-plugin-FL

export REPO_DIR="$PWD"
export MODEL_DIR=/data/models/Qwen/Qwen3.6-27B
export MODEL_NAME=qwen3.6-27b
export TP_SIZE=4

test -f "$MODEL_DIR/config.json"
```

The validated models are `Qwen3.6-27B` (dense) and `Qwen3.6-35B-A3B` (MoE). The
image expects the host model directory to be mounted at
`/data/models/Qwen`, so a host directory such as `/mnt/share/user_homes/models`
is mounted to `/data/models/Qwen` and the model is addressed inside the container
as `/data/models/Qwen/Qwen3.6-27B`.

If the model is not already present, it can be downloaded with ModelScope. Keep
weights on the host so that they survive container recreation.

```bash
modelscope download \
  --model Qwen/Qwen3.6-27B \
  --local_dir /data/models/Qwen/Qwen3.6-27B
```

Do not set a network proxy permanently. If a proxy is required for a download,
export it only in the current shell and unset it when the download finishes.

## 3. Pull the validated image

Authenticate first if the Harbor registry requires it. Do not put credentials
in scripts or shell history.

```bash
docker login harbor.baai.ac.cn

export IMAGE=harbor.baai.ac.cn/plugin/vllm-plugin-fl:v0.32.0-iluvatar-ci
docker pull "$IMAGE"
docker image inspect "$IMAGE" --format '{{json .RepoDigests}}'
```

For a bit-for-bit reproducible deployment, use the manifest digest from the
software-stack table after confirming that the registry still exposes it.

## 4. Verify the image runtime

This check confirms the CoreX stack inside the image before a service is started.
The image was built against a `0.32.0+empty` vLLM wheel, so the build asserts
below are the tested contract; a device must be visible for the accelerator check
to pass.

```bash
docker run --rm \
  --privileged \
  --ipc=host \
  --shm-size=64g \
  -v /dev:/dev \
  -v /lib/modules:/lib/modules \
  -v /usr/local/corex-4.5.0/lib64/libcuda.so.1:/usr/local/corex/lib64/libcuda.so.1 \
  -v /usr/local/corex-4.5.0/lib64/libixml.so:/usr/local/corex/lib64/libixml.so \
  -e GEMS_VENDOR=iluvatar \
  -e VLLM_PLUGINS=fl \
  -e USE_FLAGGEMS=1 \
  --entrypoint /bin/bash \
  "$IMAGE" -lc '
set -euo pipefail
unset PYTHONPATH
ixsmi || nvidia-smi || true
python3 -c "
import flag_gems
import torch
import triton
import vllm

assert vllm.__version__.startswith(\"0.32.0\"), vllm.__version__
assert \"empty\" in vllm.__version__, vllm.__version__
assert torch.__version__.startswith(\"2.10\"), torch.__version__
assert flag_gems.__version__.startswith(\"5.5.0\"), flag_gems.__version__
assert triton.__version__.startswith(\"3.6.0\"), triton.__version__
print(f\"vLLM={vllm.__version__}\")
print(f\"PyTorch={torch.__version__}\")
print(f\"Triton={triton.__version__} (FlagTree iluvatar backend)\")
print(f\"FlagGems={flag_gems.__version__}\")
"
python3 -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.device_count())"
'
```

## 5. Start the inference service

The command mounts the current plugin checkout and installs it into the container
without resolving dependencies. This preserves the validated image runtime while
ensuring that the service runs the same plugin revision as the repository
checkout.

```bash
docker run --rm -d \
  --name vllm-fl-iluvatar \
  --privileged \
  --ipc=host \
  --shm-size=64g \
  --hostname vllm-plugin-fl \
  --user root \
  --ulimit nofile=65535:65535 \
  -p 8000:8000 \
  -v "$REPO_DIR:/workspace/vllm-plugin-FL" \
  -v /dev:/dev \
  -v /lib/modules:/lib/modules \
  -v /data:/data \
  -v /mnt/share/user_homes/models:/data/models/Qwen:ro \
  -v /usr/local/corex-4.5.0/lib64/libcuda.so.1:/usr/local/corex/lib64/libcuda.so.1 \
  -v /usr/local/corex-4.5.0/lib64/libixml.so:/usr/local/corex/lib64/libixml.so \
  -e VLLM_PLUGINS=fl \
  -e USE_FLAGGEMS=1 \
  -e GEMS_VENDOR=iluvatar \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  -e VLLM_DISABLE_COMPILE_CACHE=1 \
  -e MODEL=/data/models/Qwen/Qwen3.6-27B \
  -e MODEL_NAME=qwen3.6-27b \
  -e TP_SIZE=4 \
  --entrypoint /bin/bash \
  "$IMAGE" -lc '
set -euo pipefail
unset PYTHONPATH
cd /workspace/vllm-plugin-FL
python3 -m pip install \
  --no-build-isolation \
  --no-deps \
  -e .
python3 -c "from vllm.platforms import current_platform; assert current_platform.vendor_name == \"iluvatar\", current_platform"
exec vllm serve "$MODEL" \
  --served-model-name "$MODEL_NAME" \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size "$TP_SIZE" \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.70 \
  --compilation-config "{\"cudagraph_mode\":\"PIECEWISE\",\"cudagraph_capture_sizes\":[1,2,4,8,16,32,64,128,256]}" \
  --trust-remote-code
'
```

Notes on this command:

- CoreX devices are exposed through `--privileged`, `-v /dev:/dev`,
  `-v /lib/modules:/lib/modules`, the two CoreX library mounts, and
  `CUDA_VISIBLE_DEVICES`. `--gpus all` belongs to the NVIDIA Container Toolkit
  and is not used here.
- `--compilation-config` must be passed explicitly with a short
  `cudagraph_capture_sizes` list. Leaving it out keeps `PIECEWISE` as the
  upstream default but keeps the upstream capture list of roughly 51 sizes,
  which runs out of memory during graph warm-up.
- `--gpu-memory-utilization 0.70` is the validated value. Higher values make the
  graph warm-up allocation fail.
- Do **not** set `USE_FLAGGEMS=0`. Doing so disables the validated FlagGems
  operator path and is not a supported configuration.
- Do **not** set `VLLM_FL_PREFER=vendor`. The validated policy is the checked-in
  `prefer: flagos` dispatch order.
- Do not modify `is_cuda_alike` or the graph `splitting_ops` to force CUDA code
  paths. CoreX reports `is_cuda_alike() == False` by design, and the validated
  configuration already accounts for it.

The Iluvatar defaults described in the software-stack section are injected by the
plugin, so `cudagraph_mm_encoder`, `use_inductor_graph_partition`, and
`fuse_rope_kvcache_cat_mla` normally do not need to be passed on the command line.

## 6. Verify inference

Follow startup logs in one terminal:

```bash
docker logs -f vllm-fl-iluvatar
```

Wait for the OpenAI-compatible endpoint in another terminal:

```bash
for attempt in $(seq 1 120); do
  if curl --silent --fail http://127.0.0.1:8000/v1/models >/dev/null; then
    echo "service is ready"
    break
  fi
  if ! docker inspect -f '{{.State.Running}}' vllm-fl-iluvatar 2>/dev/null \
      | grep -q true; then
    docker logs vllm-fl-iluvatar
    exit 1
  fi
  if [ "$attempt" -eq 120 ]; then
    echo "service did not become ready" >&2
    docker logs vllm-fl-iluvatar
    exit 1
  fi
  sleep 5
done
```

Send a deterministic chat request:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.6-27b",
    "messages": [
      {"role": "user", "content": "Reply with exactly: vLLM FL is ready"}
    ],
    "temperature": 0,
    "max_tokens": 32
  }'
```

The deployment is successful when `/v1/models` returns HTTP 200 and the chat
request returns a non-empty `choices[0].message.content` without a server-side
error.

For the full acceptance check, use the repository's official Qwen3.6 test cases
and read their JSON result rather than relaxing the expected terms. A text run
that drifts a few tokens away from the reference wording indicates a compilation
misconfiguration, not a tolerant test.

Stop the example service with:

```bash
docker stop vllm-fl-iluvatar
```

## 7. CI dependency reuse and image maintenance

The `0.28.0` base-image entry above records image ancestry only. It is **not**
the deployment tag or a supported runtime version for this checkout. Deploy
`v0.32.0-iluvatar-ci`; do not use an old 0.28 wheel to rebuild this environment.

Iluvatar CI reuses the FlagGems-vllm package preinstalled in the image. Setup
reports its package version and fails if it is missing; it never installs or
replaces FlagGems-vllm, even when Git source metadata is unavailable. Updating
that dependency belongs in image maintenance, not the CI setup job. Package
version alone is not source-revision evidence. CI also reuses pytest-xdist >=3
and installs it only if missing or too old. The checked-out plugin is always
installed with `--no-deps --no-build-isolation -e .`.

The image must already supply the CoreX runtime, empty vLLM, FlagTree/Triton,
FlagGems, FlagGems-vllm, build tools, and test dependencies. Image metadata alone
does not prove that these are present: run steps 4–6 in a newly created container
and retain its package inventory, source revisions, installation log, and real
inference response. Installing additional dependencies during that check means
it did not establish the plugin-only installation contract.

## Troubleshooting

- **Out of memory during graph warm-up:** lower `--gpu-memory-utilization`
  (`0.70` is validated), and keep the explicit `--compilation-config` with the
  short `cudagraph_capture_sizes` list.
- **`NameError: MLARoPE...` at startup:** graph partitioning is active while the
  RoPE/MLA fusion is not disabled. Confirm the plugin revision sets
  `fuse_rope_kvcache_cat_mla = false` for Iluvatar, and do not enable that fusion
  manually.
- **Multi-image requests return wrong content or ordering:** multimodal encoder
  CUDA Graph capture is still enabled. Confirm the plugin revision sets
  `cudagraph_mm_encoder = false` for Iluvatar.
- **Text output diverges from eager mode a few tokens in:** compiled graph
  partitioning is not active. Confirm the plugin revision sets
  `use_inductor_graph_partition = true` for Iluvatar.
- **Plugin is not active:** confirm the container has `VLLM_PLUGINS=fl` and that
  `current_platform.vendor_name` reports `iluvatar`.
- **FlagGems is not active:** confirm `USE_FLAGGEMS=1` and
  `GEMS_VENDOR=iluvatar`. Do not replace the checked-in dispatch policy with an
  ad-hoc whitelist, and do not disable FlagGems to work around an operator
  failure.
- **`docker` is not found inside a container:** run Docker commands from the
  host. The adapted development container does not ship a Docker CLI.
- **A model-specific operator fails:** retain the checked-in Iluvatar policy,
  reproduce the failure against native PyTorch/vLLM, and only then update
  [`iluvatar.yaml`](../../vllm_fl/dispatch/config/iluvatar.yaml).


## Ordinary MLA (experimental)

The Iluvatar backend provides an ordinary MLA route for vLLM 0.32.0. It uses
upstream Triton MLA decode, FlagGems variable-length prefill, FP32 Triton
partial attention for chunked-context merging, and Iluvatar cache write/gather
implementations for the empty vLLM build. Non-MLA models continue
to use the existing Triton attention route.

A real `DeepSeek-V2-Lite-Chat` BF16 model completed eager-mode prefill and decode
with tensor parallelism 2 on BI-V150. Accelerator unit tests compare BF16/FP16
prefill and decode outputs and log-sum-exp against FP32 PyTorch references,
including noncontiguous cache blocks and context chunks. These checks are not
an NVIDIA upstream token-precision comparison; that alignment gate remains open.

Use the same runtime and plugin installation described above, then start with:

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm serve /data/models/DeepSeek-V2-Lite-Chat \
  --tensor-parallel-size 2 \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --enforce-eager \
  --max-model-len 512 \
  --max-num-seqs 2 \
  --max-num-batched-tokens 512 \
  --gpu-memory-utilization 0.8 \
  --no-enable-prefix-caching \
  --trust-remote-code
```

This is an eager-mode smoke configuration, not a throughput recommendation.
Prefix caching can also be enabled with `--enable-prefix-caching`. An eager BF16
TP2 regression with a 64-token prefill budget verified identical greedy token IDs
for cold, cached, and cache-reset requests on three English/Chinese prompts;
the cached requests reused 112, 48, and 64 tokens respectively. Partial attention
outputs stay FP32 until the LSE-weighted merge to avoid premature BF16 rounding,
and output layouts are compact so both merge inputs have matching head strides.
This validates cache consistency, not general response quality or NVIDIA precision
alignment. The FP32 partial path prioritizes correctness; its throughput and
long-context memory/performance have not been benchmarked.
Sparse MLA/DSA and quantized KV caches are unsupported and rejected explicitly.
CUDA Graph, compiled execution, other MLA architectures, and long-context
performance have not been validated by this adaptation.
