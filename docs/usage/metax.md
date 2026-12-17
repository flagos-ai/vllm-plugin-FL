# MetaX deployment on vLLM 0.32

The `0.5.0-dev` branch targets vLLM **0.32.0**. The published CI image
uses [FlagOS MetaX Runtime 2.3.0][metax-runtime] and adds the vLLM and
FlagGems-vLLM wheels. Install the checked-out FL plugin with the setup step
below. The published MACA 3.8.1.3 release images are listed for reproducing
the original adaptation and FlagCX validation.

[metax-runtime]: https://flagos-ai.github.io/release-info/zh-cn/runtime/metax-maca3.10.1.11/

## Runtime and build

| Component | Configuration |
|---|---|
| Published CI image | `harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl:v0.32.0-metax-dev@sha256:86bd361c4d9f27423f73abff6e7bf2c4cd7c73bbbce45d56d6126a7fe4e3e47f` |
| Base image | `harbor.baai.ac.cn/flagos-runtime/flagos-runtime-metax-maca3.10.1.11:2.3.0` |
| Base digest | `sha256:4b4dae74dacdabf275fd3ea01b48770de30377d3f05dcb875bcfa9f0e867475a` |
| Native runtime | Python `3.12`, MACA SDK `3.10.1.11`. The Runtime lists host driver `3.100.1` for MetaX C550. |
| PyTorch | `2.13.0+metax3.10.1.3` |
| FlagGems | `5.4.0` |
| FlagTree / vendor Triton | `0.7.0+metax3.6` (default compiler) / `3.6.0+metax3.10.1.3torch2.13` |
| FlagGems-vLLM | `0.3.0.dev20261129` from the FlagOS daily index |
| vLLM | `0.32.0+flagos` empty wheel from the FlagOS MetaX index |
| MACA FlashAttention | `2.6.3+metax3.10.1.3torch2.13` |
| Native FLA / FlashMLA / FlashInfer | `0.5.0+metax3.10.1.3torch2.13` / `1.0.1+metax3.10.1.3torch2.13` / `0.2.6+metax3.10.1.3torch2.13` |
| Build dependency resolver | pip with `PYTHONPATH=/opt/triton` so pip can see the vendor Triton distribution |
| Published MACA 3.8.1.3 release image | `harbor.baai.ac.cn/plugin/vllm-plugin-fl:v0.32.0-metax-release@sha256:fc28a0284a7fc703cad89dd9041ec19d35b7db59850cf699141f4a3f4b4da6c7` |
| Optional FlagCX release image | `harbor.baai.ac.cn/plugin/vllm-plugin-fl:v0.32.0-metax-flagcx0130-release-914dd1d@sha256:b8579e0baa84898822e7592580c360e2d1405ba7b67d231f3d99740f6e03df4f` |
| Optional FlagCX | `v0.13.0`, [`0beba7aa7e76cc0885a9929f1975857bcd310d5e`](https://github.com/flagos-ai/FlagCX/commit/0beba7aa7e76cc0885a9929f1975857bcd310d5e); core and Python wrapper preinstalled in the optional release image |
| Model runner | CI sets `VLLM_USE_V2_MODEL_RUNNER=1`. The serving examples follow upstream selection. |
| Attention | MACA FlashAttention; separate MACA FlashAttention MLA prefill |
| Communication | MCCL; pass `--disable-custom-all-reduce` |
| Default graph mode | `PIECEWISE`; explicit eager / `NONE` is preserved |
| Execution RPC watchdog | Set `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800` before starting the service; the upstream 300-second default can expire during C550 cold GEMM tuning |

Pull the published CI image:

```bash
export IMAGE=harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl:v0.32.0-metax-dev@sha256:86bd361c4d9f27423f73abff6e7bf2c4cd7c73bbbce45d56d6126a7fe4e3e47f
docker pull "$IMAGE"
```

To build the CI image locally on a C550 host:

```bash
bash docker/build.sh --platform metax --target ci \
  --image-name vllm-plugin-fl --image-tag v0.32.0-metax-dev
export IMAGE=vllm-plugin-fl:v0.32.0-metax-dev
```

The `ci` target builds the Dockerfile's `dev` stage, which adds test
dependencies to the vLLM and FlagGems-vLLM stack from the `base` stage.

## FlagGems and FlagTree requirements

The CI image installs the published FlagGems-vLLM wheel for routed top-k with
correction bias, padding and sigmoid scaling. FlagGems and FlagTree come from
the Runtime. The original MACA 3.8.1.3 release used the `e005571` FlagGems-vLLM
pin for the same public routing interface.

The FlagGems-vllm 0.3 cache writer handles block gaps but assumes compact token
and head strides. The plugin uses a stride-aware, C550-safe Triton writer for
vLLM 0.32's packed K/V layout. An upstream FlagGems-vllm writer needs equivalent
page/head-stride support before replacing this fallback. No new FlagGems or
FlagTree upstream commit is required for the tested configuration.

The pinned MoE alignment kernel also assumes every routed expert ID is valid.
vLLM 0.32 uses `-1` for padded routes during warmup and graph capture. MetaX
therefore uses the plugin's bounds-checked alignment kernels, preserving the
router's IDs and weights while excluding invalid routes from counting and
scatter. This covers the default 256-slot warmup as well as smaller batches.
An upstream FlagGems replacement must handle invalid expert IDs in both the
count and scatter stages before this compatibility path can be removed.

FlagTree supplies the `triton` namespace through `/opt/flagtree` in this image's
`PYTHONPATH`. Preserve that entry when adding paths for optional components:

```bash
export PYTHONPATH="/path/to/extra/source${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import triton; print(triton.__version__, triton.__file__)'
```

The expected import is Triton `3.6.0` from `/opt/flagtree`. The plugin keeps
legacy Triton 3.0 AST workarounds disabled on this compiler. The local cache and
GDN launch changes account for MACA's resource limits without replacing the
FlagTree compiler.

Cold tuning can also occur on the first request for a new matrix shape. Set the
positive execution-RPC timeout shown above before the service imports vLLM.
This setting is separate from HTTP client timeouts. The MetaX test runner
applies it from the platform configuration.

## Start an isolated container

Check `mx-smi` and select idle cards before starting. The host needs Docker,
`/dev/dri` and `/dev/mxcd`. Set `MODEL_ROOT` to a directory containing complete
checkpoints. The examples use `Qwen3.5-4B` and `Qwen3.6-35B-A3B` directly under
that directory.

```bash
export MODEL_ROOT=/data/models
export CONTAINER=metax-vllm032
docker run -d --name "$CONTAINER" \
  --hostname vllm-plugin-fl --ipc=host --shm-size=64g \
  --device /dev/dri:/dev/dri --device /dev/mxcd:/dev/mxcd \
  -e GEMS_VENDOR=metax -e VLLM_PLUGINS=fl \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 \
  -e MACA_VISIBLE_DEVICES=0,1,2,3 \
  -v "$MODEL_ROOT":/data/models:ro \
  -v "$PWD":/src \
  --entrypoint bash "$IMAGE" -lc 'sleep infinity'

docker exec "$CONTAINER" python -m pip install --no-index \
  --no-build-isolation --no-deps /src
```

The CI image includes test dependencies. To install the checkout in editable
mode, run `bash .github/scripts/metax/setup.sh` from `/src` in the container.
The setup uses `--no-deps` to preserve the image's Python stack.

## Run inference or serving

Start `Qwen3.5-4B` on one C550 with the default `vllm serve` configuration:

```bash
docker exec "$CONTAINER" vllm serve /data/models/Qwen3.5-4B
```

Long-running remote commands, including installation, tests and serving, should
run in a named `tmux` session. Stop the default server before reusing port 8000
for the following bounded Qwen3.6-35B-A3B smoke profile with four C550s
and eager execution.

```bash
docker exec "$CONTAINER" bash -lc '
  vllm serve /data/models/Qwen3.6-35B-A3B \
    --served-model-name metax-qwen36 \
    --host 127.0.0.1 --port 8000 \
    --tensor-parallel-size 4 \
    --max-model-len 2048 \
    --max-num-batched-tokens 512 --max-num-seqs 4 \
    --gpu-memory-utilization 0.70 \
    --disable-custom-all-reduce \
    --enforce-eager'
```

The recorded HTTP smoke uses the following limits. Choose limits for the
actual checkpoint and workload when deploying the service.

| Option | Purpose and effect in this smoke profile |
|---|---|
| `--tensor-parallel-size 4` | Shards the 35B-A3B checkpoint over four C550s and exercises inter-device collectives. |
| `--max-model-len 2048` | Bounds each request's combined prompt and generated context to 2,048 tokens for the short text and generated-image requests shown here. Longer requests require a larger limit. |
| `--max-num-batched-tokens 512` | Caps the scheduler's token budget per iteration at 512. Longer prefills are chunked, and throughput depends on the chosen budget. |
| `--max-num-seqs 4` | Caps concurrent scheduler sequences at four for this small HTTP smoke. Additional requests queue and peak concurrency is limited. |
| `--gpu-memory-utilization 0.70` | Caps each engine worker's memory budget at 70% of its C550. This reserves less KV-cache capacity and lowers available concurrency compared with the standard Gate's 0.90 setting. |
| `--disable-custom-all-reduce` | Uses the validated MCCL collective path on MetaX. |
| `--enforce-eager` | Selects eager execution for the eager/graph comparison. |
| `--served-model-name`, `--host`, `--port` | Match the example client's model name and container-local loopback endpoint. |

These values reproduce the recorded short-request smoke. The standard
`adaptation_gate` profiles use their checked-in model and platform YAML,
including 8,192-token contexts and memory utilization 0.90.

Remove `--enforce-eager` to exercise the plugin's PIECEWISE graph default.
Keep the same model, prompts and sampling parameters when comparing modes.
Port 8000 in this example is inside the container:

```bash
docker exec "$CONTAINER" curl http://127.0.0.1:8000/v1/models
docker exec "$CONTAINER" curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"metax-qwen36","messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":128,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'
```

### GLM-5.3-Flash-W8A8 with MTP

On eight 64 GiB C550s, install the checkout in the MACA 3.8.1.3 release
image and mount the original MetaX W8A8 checkpoint read-only. The native
multimodal model and one-token MTP drafter share the checkpoint directory.
The eager smoke profile allows text or one image and a 2,048-token context.
It uses per-token symmetric INT8 activations, per-channel INT8 weights and
the checkpoint's BF16 exclusions. Keep the release image digest above for its
MACA FlashMLA, FlagGems and FlagGems-vLLM APIs. The example appends two
operator names to the existing FlagGems blacklist for this serving process:

- `bmm_out` uses native `aten::bmm.out` for the mHC K=4 reduction. The
  installed FlagGems kernel requires K≥16.
- `mm` uses native `aten::mm`. The release's FP32 split-K kernel accumulates
  partial products in varying order on the mHC projection, which can change
  greedy tokens on repeated inputs.

The blacklist applies to all calls of those names in the process. Revisit
each entry when the corresponding shape passes correctness and repeatability
checks on the selected stack.

The MetaX mHC adapter applies vLLM's optional RMSNorm. For four-stream mHC
with two to four rows, it runs the native pre-mix one row at a time so a K1
verify step uses the same reduction order as single-token decode.

The tested checkpoint revision is `6df7a9b0309e530094e29b2a6ced3e21bed6c16d`.
[MetaX checkpoint](https://www.modelscope.cn/models/metax-tech/GLM-5.3-Flash-W8A8)

```bash
bash examples/glm53_flash_w8a8_metax.sh /models/GLM-5.3-Flash-W8A8
```

#### Optional C550 graph profile

The original example above retains the eager smoke configuration. For text
serving with native K1 verification, use the graph example on eight C550s
with the matching FlagGems and FlagGems-vLLM providers. The graph profile
requires the physical-page indexer, staged BF16 sparse MLA, fixed FP32 mHC
projection and clamped W8A8 expert APIs. Check these capabilities before
switching from the release smoke profile.

```bash
bash examples/glm53_flash_w8a8_metax_graph.sh /models/GLM-5.3-Flash-W8A8 --language-model-only
```

The short and medium profile uses 4096 batched tokens, a 17408-token limit
and 17.25 GiB of KV per GPU. For 65536 input tokens and 1024 generated
tokens, append `--max-model-len 66560 --kv-cache-memory-bytes 17716740096`.
The 64-request scheduler limit includes no guarantee that 64 long requests
fit in cache. The attention and indexer partitions exchange queries and
indices while cache pages remain replicated.

The example uses a complete YAML configuration. A caller-supplied
`VLLM_FL_CONFIG` replaces that file. The shell appends process-local ATen
exclusions to `VLLM_FL_FLAGOS_BLACKLIST_APPEND`. An explicit whitelist takes
precedence. Keep the existing `mm` and `bmm_out` guards above. For the C550
profile, `index_select` and `index_copy_` use native strided and mixed-state
semantics. The generic FP8 paged dot path is excluded in favor of the FGV
physical-page API. Native `linear`, `full`, `fill_scalar_`, `slice` and
`transpose` avoid small GEMM, autotuning and view overhead. Keep `copy_`
enabled. Remove a guard only after checking its affected shapes and replay.

## Validation

The adaptation has CPU regression coverage for attention selection and cache
updates, MLA prefill, GDN output/state layout, MCCL/CUDA runtime ABI, native
operator ownership, version-gated shims and delayed MoE patch installation.
The GPU test independently compares the chunk-state kernel against a Torch
reference for variable sequence lengths and both natural/base-2 exponentials.

[PR #849](https://github.com/flagos-ai/vllm-plugin-FL/pull/849) records
validation of the published MACA 3.10.1.11 CI image on C550 hosts at
checkout `1e954a08`. Those runs used upstream model-runner selection.

| Check | Result |
|---|---|
| Unit tests | 2,739 passed, 362 skipped |
| Functional tests | 32 passed, 72 skipped |
| E2E inference | 4/4 passed for Qwen3.6-27B and Qwen3.6-35B-A3B in TP4 eager and graph modes |
| E2E adaptation Gate | 4/4 passed across the same models and modes |
| Benchmark | Qwen3-0.6B serving smoke passed |

The original adaptation results below used the MACA 3.8.1.3 stack on
`bm-zksg-wx-zone1-d-mc550-64g-2-126`:

| Check | Result |
|---|---|
| Local CPU regression scope, including FlagCX policy and cross-platform contracts | 309 passed; 73 accelerator cases skipped locally |
| Real allocator/cache writer/attention | 24 passed; exact K/V writes, maximum attention error 0.0078125 |
| FlagOS operators, Gemma RMSNorm/MRoPE, full GDN and convolution/preparation | 33 GPU cases passed |
| vLLM runner selection | 80 passed in the GPU image |
| Model runner / compatibility symbols | 12 passed in the GPU image |
| MoE router lifecycle and padded softmax/sigmoid | 22 CPU contracts and four GPU numerical cases passed |
| Qwen3.5-4B, TP1 eager | Correct text answers across four batches, including long/short mixing and repeated requests |
| Qwen3.5-4B, TP1 PIECEWISE | Captured sizes 1/2/4; all nine requests match eager token for token |
| Qwen3.6-35B-A3B, TP4 eager | HTTP model discovery, France/arithmetic/repeated text and generated-image recognition passed |
| Qwen3.6-35B-A3B, TP4 PIECEWISE | Captured sizes 1/2/4 with MoE/MCCL; HTTP text matches eager and image smoke facts pass |
| Original 35B CI request settings | Text and image substring matchers pass |

The cache regression uses actual allocator views, nonzero layer offsets,
528-to-16 block subdivision, both supported cache layouts, and the model's
16-query-head / 4-KV-head / 256-head-dimension geometry. It checks every written
K/V element before comparing prefill, decode and mixed attention outputs with
an independent float32 reference. The eager model check retains the default
multimodal profiling and compares France/arithmetic/greeting answers with a
Transformers reference using the same checkpoint and chat template.
The TP4 HTTP check uses the serving options shown above, temperature zero and
`chat_template_kwargs={"enable_thinking": false}`; the image contains
"Hello VLM" in a blue rectangle. It verifies the visible text, color and shape
independently of the wording of the description.
The TP4 image descriptions differ between execution modes: the graph response
identifies the small yellow text as white. The smoke checks OCR and the blue
rectangle, not detailed visual accuracy. The original CI request enables
thinking and exhausts its 256-token budget on the image; its substring checks
pass on the generated draft. The explicit no-thinking requests above produce
complete answers.

```bash
# Complete MetaX unit scope in the GPU container.
python tests/run.py --platform metax --device c550 --scope unit

# Focused kernel and patch checks.
python -m pytest \
  tests/unit_tests/attention/test_metax_chunk_delta_h.py \
  tests/unit_tests/attention/test_metax_paged_attention_numerics.py \
  tests/unit_tests/attention/test_metax_gdn_numerics.py \
  tests/unit_tests/attention/test_metax_gdn_prep_numerics.py \
  tests/unit_tests/ops/test_metax_qwen35_numerics.py \
  tests/unit_tests/dispatch/test_metax_patches.py -v -s

# Existing serving acceptance case.
FL_TEST_PLATFORM=metax FL_TEST_DEVICE=c550 \
FL_TEST_MODEL=qwen3_6 FL_TEST_CASE=35b_a3b_tp4_eager \
python -m pytest tests/e2e_tests/serving/test_serving_smoke.py -v -s
```

Results from PR [#554](https://github.com/flagos-ai/vllm-plugin-FL/pull/554)
belong to vLLM 0.28. They do not establish a 0.32 inference or graph pass.

## Original adaptation Gate

Run the original [adaptation Gate](../../tools/adaptation-gate-cases/README.md)
for both checkpoints and both execution modes. The recorded results in this
section used the MACA 3.8.1.3 stack. Each row below runs
`text_single` (one request), `text_concurrent_8` (eight), `image_single` (one),
`image_concurrent_8` (eight), and `mixed_concurrent_8` (four text plus four
image). The full matrix has 20 scenarios and 104 requests. A row passes only
when all five scenarios pass and all 26 responses pass every quality check.

| Model | Mode | Original Gate result |
|---|---|---|
| Qwen3.6-27B | eager | 5/5 scenarios, 26/26 requests passed |
| Qwen3.6-27B | PIECEWISE graph | 5/5 scenarios, 26/26 requests passed with execution-RPC watchdog 1800 seconds; capture sizes 1/2/4/8 |
| Qwen3.6-35B-A3B | eager | 5/5 scenarios, 26/26 requests passed |
| Qwen3.6-35B-A3B | PIECEWISE graph | 5/5 scenarios, 26/26 requests passed; actual capture sizes 1/2/4/8 |

The recorded 35B runs use TP4, BF16, `max_model_len=32768`, eight scheduler
slots, `max_num_batched_tokens=1024` and memory utilization 0.70. The original
client sends temperature-zero, no-thinking requests, with its 512-token long
text budget and 128-token default budget unchanged. The test helper allowed
240 health checks at ten-second intervals and confirmed readiness before
starting `run_test.sh`. `SERVICE_TIMEOUT=2400` and `REQUEST_TIMEOUT=900`
configure readiness and per-request wall-clock limits; prompts and quality
thresholds are unchanged. This is a separate acceptance scope from the earlier
HTTP smoke.
The first requests for new prompt or batch shapes can trigger additional
FlagGems GEMM tuning after graph capture. The recorded 27B graph service took
about 738 seconds to initialize; its first long-text Gate request completed in
about 210 seconds with all quality checks passing.
That initial run then hit the upstream 300-second internal RPC deadline during
image GEMM tuning, closing the engine and leaving later requests unavailable.
The complete five-scenario rerun with the documented 1800-second execution-RPC
timeout passed all 26 requests. It reused compilation caches (about 22 seconds
to initialize); its single image took about 114 seconds and concurrent image
requests about 281–286 seconds. The client timeout remained 900 seconds.
Across the four successful model/mode rows, all 20 scenarios and all 104
responses passed every original quality check. The initial failed reports and
server trace are retained separately.

The Gate README permits a custom server command. Inside the container, start
one service in its own terminal or remote `tmux` session:

```bash
export GATE_DIR=/src/tools/adaptation-gate-cases
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
export MODEL_PATH=/data/models/Qwen3.6-35B-A3B
export SERVED_MODEL_NAME=qwen
export MODE=eager PORT=18320
export RESULTS_DIR=/work/gate-results/35b-eager
export SERVER_PID_FILE="$RESULTS_DIR/server.pid"
mkdir -p "$RESULTS_DIR"
mode_args=()
if [[ "$MODE" == eager ]]; then mode_args=(--enforce-eager); fi
printf '%s\n' "$$" > "$SERVER_PID_FILE"
exec vllm serve "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" --host 127.0.0.1 --port "$PORT" \
  --tensor-parallel-size 4 --dtype bfloat16 \
  --max-model-len 32768 --max-num-batched-tokens 1024 --max-num-seqs 8 \
  --gpu-memory-utilization 0.70 --disable-custom-all-reduce \
  --allowed-local-media-path "$GATE_DIR/images" \
  "${mode_args[@]}"
```

In another container terminal or `tmux` session, run all original files:

```bash
unset MAX_TOKENS
MODEL_PATH=/data/models/Qwen3.6-35B-A3B SERVED_MODEL_NAME=qwen PORT=18320 \
  RESULTS_DIR=/work/gate-results/35b-eager \
  SERVER_PID_FILE=/work/gate-results/35b-eager/server.pid \
  SERVICE_TIMEOUT=2400 REQUEST_TIMEOUT=900 \
  bash /src/tools/adaptation-gate-cases/run_test.sh
```

Stop that service before changing modes. Repeat with `MODE=graph`, port 18321
and a distinct `35b-graph` results directory, then repeat both modes with a
complete Qwen3.6-27B checkpoint. Each row produces five JSON reports containing
the actual prompts, outputs, checks and request counts. Keep all reports even
when one scenario fails; `run_test.sh` runs all three pytest files.

## Optional FlagCX validation

Select the complete FlagCX release image before running the container setup.
It extends the MACA 3.8.1.3 release with the pinned v0.13.0 native core and
Python interservice wrapper.

```bash
export IMAGE=harbor.baai.ac.cn/plugin/vllm-plugin-fl:v0.32.0-metax-flagcx0130-release-914dd1d@sha256:b8579e0baa84898822e7592580c360e2d1405ba7b67d231f3d99740f6e03df4f
docker pull "$IMAGE"
export MODEL_ROOT=/data/models
export CONTAINER=metax-vllm032-flagcx

docker run -d --name "$CONTAINER" \
  --hostname vllm-plugin-fl --ipc=host --shm-size=64g \
  --device /dev/dri:/dev/dri --device /dev/mxcd:/dev/mxcd \
  -e GEMS_VENDOR=metax -e VLLM_PLUGINS=fl \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 \
  -e MACA_VISIBLE_DEVICES=0,1,2,3 \
  -v "$MODEL_ROOT":/data/models:ro \
  -v "$PWD":/src \
  --entrypoint bash "$IMAGE" -lc 'sleep infinity'

docker exec "$CONTAINER" python -m pip install --no-index \
  --no-build-isolation --no-deps /src
```

The image provides `/opt/FlagCX/build/lib/libflagcx.so`,
`/opt/FlagCX/plugin/interservice/flagcx_wrapper.py` and their provenance in
`/opt/FlagCX/provenance.json`. It presets `FLAGCX_PATH=/opt/FlagCX`, prepends
`/opt/FlagCX` to `PYTHONPATH` while retaining `/opt/flagtree`, and prepends the
core library directory to `LD_LIBRARY_PATH`.

The published OCI index is `sha256:b8579e0baa84898822e7592580c360e2d1405ba7b67d231f3d99740f6e03df4f`.
Its Linux/amd64 manifest is `sha256:3f0b024d0475a1f7920506c88a3df3984b2f95df9efcc2f8fb6e16da288eea58`.
The core SHA256 is
`33b3c77248366928f89b6b75ad6b5eb579126512d39381ebd59a4c245896f0ad`,
and the wrapper SHA256 is
`a791806a0ab36da872cd200b5466c36001ef798c8fb444fc62b1d1f6805ca5cf`.
The core links the image's `/opt/maca/lib/libmccl.so`. A second C550 host
pulled the published digest and verified both payload hashes. A fresh
network-isolated container installed only the FL plugin and passed the
four-rank native collective suite and all four standard TP4 adaptation Gate
profiles for Qwen3.6-27B and Qwen3.6-35B-A3B in eager and PIECEWISE modes.
Native Runner V2 was selected with its override unset. All 20 scenarios,
104 logical requests and 1,040 quality checks passed. The source commit,
commands, model metadata, JSON reports and server logs are in the
[release and Gate evidence](https://github.com/physics31415926/vllm-plugin-FL/tree/5c2e60506ec129f03e0548fb6c0c6f1e477c0310/pr693-914dd1d3-flagcx-release).

The core-only configuration uses Gloo for Torch control/bootstrap groups and
`CommunicatorFL` / `PyFlagcxCommunicator` for device collectives. The plugin
requires successful MetaX FlagCX initialization instead of silently falling
back. It uses vLLM's opaque collective operators in this configuration so
Dynamo does not trace ctypes. With explicit MetaX runner V2, `MetaxCommunicatorFL`
reuses the existing FlagCX-only CUDA API bridge to satisfy the native graph
coordinator's `CudaCommunicator` type and capture-attribute contract. It does
not initialize a second PyNCCL or custom-all-reduce communicator. Default MCCL
execution is unchanged. Group APIs
pass the communicator for the new FlagCX ABI and retain legacy signatures.

Run the real device tests on free cards, using two or four processes:

```bash
cd /src
torchrun --standalone --nproc-per-node=2 --module pytest --noconftest \
  tests/functional_tests/distributed/test_metax_flagcx_collectives.py \
  -q -s -p no:cacheprovider
```

The suite has four unique cases per topology: FP32/BF16 eager collectives and
FP32/BF16 graph replay. It verifies all-reduce, all-gather, reduce-scatter,
broadcast, all-gatherv, reduce-scatterv and point-to-point exchange against CPU
references. Graph cases change inputs for three replays. The recorded runs in
this section used a single physical host. Both the two-rank and
four-rank runs passed all four cases on every rank; the communicator must be
available and enabled. A single-process skip is not a FlagCX validation result.
Qwen3.5-4B TP2 eager and PIECEWISE serving also passed HTTP text, repeated-request
and image smoke checks with the enabled FlagCX communicator. The PIECEWISE run
captured graph sizes 1/2/4 and recorded successful native FlagCX calls during
capture on both workers. Its first profile took about 376 seconds and engine
initialization about 689 seconds on the tested cold cache. Worker stacks showed
FlagGems GEMM autotuning in this stage. Allow sufficient startup time for a cold
cache.

To reproduce the serving scope inside the container, use a complete 4B checkpoint:

```bash
export SMALL_MODEL_PATH=/data/models/Qwen3.5-4B
vllm serve "$SMALL_MODEL_PATH" \
  --served-model-name metax-flagcx --host 127.0.0.1 --port 18020 \
  --tensor-parallel-size 2 --dtype bfloat16 \
  --max-model-len 2048 --max-num-batched-tokens 512 --max-num-seqs 4 \
  --gpu-memory-utilization 0.70 --disable-custom-all-reduce \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,4]}' \
  --enforce-eager
```

This FlagCX smoke uses Qwen3.5-4B with TP2 to exercise two device ranks.
The 2,048-token context, 512-token iteration budget, four sequence slots and
0.70 memory fraction retain the bounded smoke limits and their effects listed
above. BF16 matches the tested checkpoint execution dtype. Capture sizes
`1,2,4` cover this four-sequence smoke and bound graph warmup work. The
`--disable-custom-all-reduce` flag leaves device collectives on the selected
FlagCX communicator. The service name and loopback port match the client.
These settings also define the two-host example's model and scheduler scope.
The execution-RPC timeout of 1,800 seconds permits the measured cold GEMM
compilation during startup and first-use shapes.

Remove `--enforce-eager` for the recorded PIECEWISE configuration. Use the same
temperature-zero, no-thinking API requests as the HTTP example above, with
`model=metax-flagcx`. Keep this serving check separate from the original Gate.
Pipeline/expert parallelism and FlagCX KV transfer are outside this test scope.

### Validate FlagCX across two physical hosts

Use native runner V2 for both eager and PIECEWISE on two physical hosts.

Reserve one idle MetaX GPU on each of two physical hosts. Use the same image,
plugin revision, pinned FlagCX core/wrapper and complete Qwen3.5-4B checkpoint
on both hosts. Mount the checkpoint at the same absolute path. Weights are
loaded on each host; the MP executor does not distribute model files.

Start one isolated container per host using the earlier container options,
adding `--network host` with the FlagCX release image selected above. Set `MACA_VISIBLE_DEVICES` to the
single reserved card on that host. Retain the image's original `PYTHONPATH`
(including `/opt/flagtree`) when prepending the FlagCX path as shown above.
Before launching, confirm that Torch sees one device per container and record
its physical GPU UUID. The two hosts need mutually reachable IPs and network
interfaces. Allow the rendezvous port and the dynamic TCP ports used by Gloo,
the executor message queues and the selected device transport; opening only
the master port is insufficient. Run long commands in separate named `tmux`
sessions and retain both hosts' logs.

In each container, configure the local interface and IP before starting Python:

```bash
export NODE_RANK=0                         # Set to 1 on the second host.
export VLLM_HOST_IP="<this-host-routable-IP>"
export MASTER_ADDR="<node-0-routable-IP>"
export MASTER_PORT=29500
export GLOO_SOCKET_IFNAME="<local-network-interface>"
export FLAGCX_SOCKET_IFNAME="=$GLOO_SOCKET_IFNAME"
export MCCL_SOCKET_IFNAME="=$GLOO_SOCKET_IFNAME"
export FLAGCX_USE_HOST_COMM=0
export FLAGCX_DEBUG=INFO
export FLAGCX_DEBUG_SUBSYS=INIT,COLL,NET,BOOTSTRAP,GRAPH
export FLAGCX_DEBUG_FILE=/work/flagcx-%h-%p.log
export VLLM_WORKER_MULTIPROC_METHOD=spawn
```

Set `VLLM_USE_V2_MODEL_RUNNER=1` on both hosts. Keep `GEMS_VENDOR=metax`,
`VLLM_PLUGINS=fl`, `FLAGCX_PATH` and the import/library paths from the earlier
examples. Retain the execution-RPC watchdog of 1800 seconds. Leave
`FLAGCX_HOSTID` and `FLAGCX_CLUSTER_SPLIT_LIST` unset so the core can detect the
real topology. A custom network plugin is optional; the pinned core provides
built-in network adaptors when `FLAGCX_NET_ADAPTOR_PLUGIN` is unset.

For an explicit TCP socket transport check, set `MCCL_IB_DISABLE=1` on both
hosts. This remains a native FlagCX device-collective test: the MetaX FlagCX
CCL adaptor calls MCCL internally. It does not demonstrate RDMA or GPU-direct
network performance. For an RDMA check, use the actual HCA/GID configuration
and verify the selected transport in the logs instead. See the pinned
[FlagCX network configuration](https://github.com/flagos-ai/FlagCX/blob/0beba7aa7e76cc0885a9929f1975857bcd310d5e/docs/environment_variables.md),
[network plugin contract](https://github.com/flagos-ai/FlagCX/blob/0beba7aa7e76cc0885a9929f1975857bcd310d5e/adaptor_plugin/net/README.md)
and [MetaX MCCL networking reference](https://developer.metax-tech.com/api/client/document/preview/467/C500_MCCLProgrammingGuide_CN.html).

First run the existing CPU-oracle and live-input graph cases on both hosts:

```bash
cd /src
FLAGCX_EXPECT_NODES=2 torchrun \
  --nnodes=2 --nproc-per-node=1 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  --module pytest --noconftest \
  tests/functional_tests/distributed/test_metax_flagcx_collectives.py \
  -q -s -p no:cacheprovider
```

Do not add `--standalone`. Keep `--noconftest`: the general `multi_gpu` marker
checks the local GPU count and would skip a one-card-per-host launch.
`FLAGCX_EXPECT_NODES=2` gathers small identity records over the CPU Gloo group
and rejects a single physical host even when its containers have different
hostnames. `FLAGCX_TOPOLOGY` records the SHA256 of each kernel boot ID,
hostname, global/local ranks, world sizes, visible device count and only the
explicit `VLLM_HOST_IP` / `MASTER_ADDR` IP settings. It does not log the raw
boot ID or the environment. Both ranks must report four passed cases and zero
skips, with two distinct boot hashes and `LOCAL_WORLD_SIZE=1`. The native
communicator must remain available and enabled.

Then start the two-node TP2 HTTP service, first in eager mode. vLLM 0.32's
[multi-node MP launch path](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/entrypoints/cli/serve.py#L218)
uses the following CLI settings; torchrun environment variables alone do not
replace `--nnodes`, `--master-addr` or `--master-port`. The second node requires
an explicit `--headless` flag.

Run on both hosts with their respective `NODE_RANK`:

```bash
export SMALL_MODEL_PATH=/data/models/Qwen3.5-4B
node_args=(--node-rank "$NODE_RANK")
if [[ "$NODE_RANK" == 0 ]]; then
  node_args+=(--host 0.0.0.0 --port 18020)
else
  node_args+=(--headless)
fi
mode_args=(--enforce-eager)
vllm serve "$SMALL_MODEL_PATH" \
  --served-model-name metax-flagcx \
  --distributed-executor-backend mp --nnodes 2 \
  --master-addr "$MASTER_ADDR" --master-port 29501 \
  --tensor-parallel-size 2 --pipeline-parallel-size 1 \
  --data-parallel-size 1 --data-parallel-backend mp --dtype bfloat16 \
  --max-model-len 2048 --max-num-batched-tokens 512 --max-num-seqs 4 \
  --gpu-memory-utilization 0.70 --disable-custom-all-reduce \
  "${node_args[@]}" "${mode_args[@]}"
```

For PIECEWISE, stop both owned service processes, replace the `mode_args`
assignment on both hosts with the following, and rerun the same command:

```bash
mode_args=(--compilation-config '{"mode":3,"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4],"cudagraph_mm_encoder":false,"use_inductor_graph_partition":false}' --cudagraph-metrics)
```

Use the same temperature-zero, no-thinking text, arithmetic, repeated-request
and image checks against the main host's port 18020 in each mode. Retain the
actual commands, responses, quality assertions, exit statuses and logs from
both hosts. Record the rank-to-host/GPU mapping, the native V2 runner class,
the `MetaxCommunicatorFL` class, and the enabled FlagCX library fingerprints.
For PIECEWISE, verify final capture of sizes 1, 2 and 4 after KV cache
allocation, and native FlagCX replay during requests on both hosts. Report
response assertion failures separately from the capture and replay evidence.

## Compatibility boundaries

- `mcoplib` is optional. Native operators retain ownership when present;
  otherwise attention cache/merge use bundled Triton kernels and the top-k
  bridge passes bias, renormalization and graph-padding metadata to the public
  FlagGems-vLLM operators.
- Unquantized MoE requires the FlagGems backend and an OOT policy allowing
  `fused_moe`. A native MoE fallback has not been validated; disabling this
  backend reports an explicit unsupported-policy error.
- The FlagGems-vllm 0.3 cache writer accepts gaps between blocks but assumes
  contiguous tokens and heads inside each block. vLLM 0.32's interleaved K/V
  cache views use the fully stride-aware Triton writer instead, including
  allocator offsets and the 528-token manager / 16-token kernel subdivision.
- Legacy torch 2.8 compilation shims and Triton 3.0 AST workarounds are enabled
  only on their matching runtimes. The CI image's PyTorch 2.13 and Triton 3.6
  use their native compiler paths.
- The MetaX sampler fallback and the third-party `triton_kernels` restriction
  remain enabled, matching the vendor's 0.32 implementation.
- The FLA chunk-state kernel retains single-stage autotuning for C550's shared
  memory limit, with the 0.32 masked-pointer and `USE_EXP2` behavior.
- Dense FlashMLA requires the vendor scheduler-object ABI, including
  `FlashMLASchedMeta`. Older tuple-based libraries are rejected with a dependency
  error. For sparse MLA, the MACA BF16 path supports a 512-wide NoPE cache
  and up to 64 local query heads. FP8 MLA caches remain unsupported.
- [Runner selection](#native-v2-runner) follows the vLLM 0.32 configuration.
  FULL graphs and additional speculative/quantized configurations require
  separate hardware validation.
- All changes are installed through the FL plugin lifecycle. Do not edit
  installed vLLM sources or copy CUDA extensions from another environment.


### Native V2 runner

Leave `VLLM_USE_V2_MODEL_RUNNER` unset to let vLLM 0.32 select the runner for
the model configuration in standalone serving. GitHub Actions sets this
variable to `1` in the MetaX CI container. For configurations using V2, MetaX uses
`vllm.v1.worker.gpu.model_runner.GPUModelRunner`. An explicit
`VLLM_USE_V2_MODEL_RUNNER=0` selects `ModelRunnerFL` where vLLM allows V1.
When the empty wheel lacks a native CPU-dispatch mapped-memory kernel,
only V2's buffer module uses its existing `NonUvaBuffer` copy fallback;
global pinned-memory and CUDA platform classification are unchanged.

This path uses upstream V2's `CUDAGraphWrapper` and its profiling and
cleanup registry with the MetaX weak-reference implementation. FL operator
dispatch is resolved after model loading, before compilation. V2 handles
model and operator registration, KV allocation and GDN metadata.
