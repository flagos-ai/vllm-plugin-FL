# Hygon Deployment Guide

Run an OpenAI-compatible service on two Hygon BW1000 64 GiB DCUs using the
pinned FlagOS Runtime 2.3.0-based CI image. The image provides the vendor runtime
and vLLM. Install the FL plugin from the revision you want to run.

## Deployment stack

| Component | Version or configuration |
|---|---|
| Base image (Linux AMD64) | `harbor.baai.ac.cn/flagos-runtime/flagos-runtime-hygon-dtk26.10:2.3.0` |
| Vendor runtime | Ubuntu 24.04 / DTK 26.10 (`/opt/dtk-26.10`) |
| Host driver | `6.4.2-V2.1.0`, as specified by the Runtime 2.3.0 release |
| Python | `3.12`, virtual environment at `/flagos` |
| PyTorch | `2.13.0+dtk2610.2610261432.gefb4e1` |
| vLLM | `0.32.0+flagos` |
| FlagGems / FlagGems-vLLM | `5.4.0` / `0.3.0.dev20261129` |
| FlagTree | `0.7.1a1+hcu3.6`, supplies the default `triton` import from `/opt/flagtree` |
| Alternate vendor Triton | `3.7.0+dtk2610.torch2120.2611032029.g56f888` under `/opt/triton` |
| NumPy | `1.26.4` |
| FlagCX | `0.14.1+dtk2610` is installed. Hygon CI uses native RCCL for TP. |
| FL plugin | Installed from the checkout by CI at job start |
| Model runner | CI selects the upstream V2 `GPUModelRunner` with `VLLM_USE_V2_MODEL_RUNNER=1` |

See the [FlagOS Runtime 2.3.0 release notes](https://github.com/flagos-ai/build-infra/blob/409097d1cad53d3329e6ff3a606e7f8e79eda8e2/runtime/hygon-dtk26.10.md)
for the inherited runtime packages and the host driver prerequisite.
Keep the vendor stack and the [Hygon dispatch policy](../../vllm_fl/dispatch/config/hygon.yaml)
together.

## 1. Check the host and select two idle DCUs

Use the Runtime 2.3.0 host driver listed above and check the host's HyHAL
installation. The container mounts `/opt/hyhal` from the host and needs
`/dev/kfd`, `/dev/mkfd`, and the render nodes for the selected DCUs. Check
utilization, memory, and KFD processes with `hy-smi` or DTK `rocm-smi`,
and confirm the render-node mapping before starting the container.

```bash
modinfo hycu | grep -E '^version|^vermagic'
head -1 /opt/hyhal/.info/version
uname -r
```

The example below uses host physical DCUs **2 and 3**, whose render nodes were
`renderD130` and `renderD131` on the earlier validation host. Resolve the
device mapping on your host before reusing these paths. With the pair isolated
in the container, its logical device indices are **0 and 1**.

```bash
ls -l /dev/kfd /dev/mkfd /dev/dri/renderD130 /dev/dri/renderD131
readlink -f /sys/class/drm/renderD130/device
readlink -f /sys/class/drm/renderD131/device
```

## 2. Prepare the image, model, and plugin checkout

The BW1000 CI matrix covers `Qwen3.6-27B` and `Qwen3.6-35B-A3B`. Their directories
must contain the original model configuration, tokenizer, and all checkpoint
shards. Set `MODEL_ROOT` to their parent directory and `PLUGIN_SRC` to an
absolute path to a regular Git checkout at the FL plugin revision to deploy.

```bash
export IMAGE=harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl:v0.32.0-hygon-dev@sha256:748eb4bc174e77f7ed3bb6a3fe71a07fd0bf97c93c41dfdf3408e5f7de9436d7
export MODEL_ROOT=/public-flash/models
export PLUGIN_SRC=/path/to/vllm-plugin-FL
export MODEL_NAME=Qwen3.6-27B
export SERVED_MODEL=hygon-qwen36
export CONTAINER=hygon-qwen36-tp2
export PORT=18035

docker pull "$IMAGE"
test -f "$MODEL_ROOT/$MODEL_NAME/config.json"
test -f "$PLUGIN_SRC/pyproject.toml"
```

For the MoE model, set `MODEL_NAME=Qwen3.6-35B-A3B` before creating the container.

## 3. Create a container for the selected pair

```bash
docker run --detach --name "$CONTAINER" \
  --network host --ipc host \
  --device /dev/kfd --device /dev/mkfd \
  --device /dev/dri/renderD130 --device /dev/dri/renderD131 \
  --group-add video \
  --security-opt seccomp=unconfined \
  --volume /opt/hyhal:/opt/hyhal:ro \
  --volume "$MODEL_ROOT:/models:ro" \
  --volume "$PLUGIN_SRC:/plugin-src" \
  --env GEMS_VENDOR=hygon --env USE_FLAGGEMS=1 --env VLLM_PLUGINS=fl \
  --env CUDA_VISIBLE_DEVICES=0,1 --env VLLM_USE_V2_MODEL_RUNNER=1 \
  --env TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  --env MODEL_PATH="/models/$MODEL_NAME" \
  --env SERVED_MODEL="$SERVED_MODEL" --env PORT="$PORT" \
  --entrypoint /bin/bash "$IMAGE" -c 'exec sleep infinity'
```

Install the plugin into the image's `/flagos` environment. The install uses
the container's build tools and keeps its preinstalled runtime dependencies.
CI uses an editable install of the test checkout through
[`setup.sh`](../../.github/scripts/hygon/setup.sh).

```bash
docker exec "$CONTAINER" /bin/bash -c '
  git config --global --add safe.directory /plugin-src &&
  exec /flagos/bin/python -m pip install --no-build-isolation --no-deps /plugin-src
'
```

Keep `TORCH_DEVICE_BACKEND_AUTOLOAD=0` and leave `FLAGCX_PATH` unset to use
native RCCL. The autoload setting prevents the installed FlagCX package from
patching `torch.distributed`.

## 4. Verify the installed stack

Run Python through Bash so the image's `BASH_ENV` selects the default FlagTree
compiler. Use `-P` to keep the current directory off the import path while
honoring the compiler's `PYTHONPATH`.

```bash
docker exec -i "$CONTAINER" /bin/bash -c 'exec /flagos/bin/python -P -B -' <<'PY'
import os
import sys
from importlib import metadata
from pathlib import Path

import torch
import triton
import vllm
import vllm_fl

expected = {
    "torch": "2.13.0+dtk2610.2610261432.gefb4e1",
    "vllm": "0.32.0+flagos",
    "flag-gems": "5.4.0",
    "flaggems-vllm": "0.3.0.dev20261129",
    "flagtree": "0.7.1a1+hcu3.6",
    "flagcx": "0.14.1+dtk2610",
    "numpy": "1.26.4",
}
for name, version in expected.items():
    actual = metadata.version(name)
    print(f"{name}: {actual}")
    assert actual == version, (name, actual, version)
assert sys.version_info[:2] == (3, 12)
assert vllm.__version__.split("+", 1)[0] == "0.32.0"
assert Path(triton.__file__).resolve().is_relative_to("/opt/flagtree")
assert os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"
assert "FLAGCX_PATH" not in os.environ
assert torch.cuda.is_available() and torch.cuda.device_count() == 2
print("vLLM:", vllm.__file__)
print("FL plugin:", metadata.version("vllm-plugin-fl"), vllm_fl.__file__)
print("Triton:", triton.__version__, triton.__file__)
print("DCUs:", [torch.cuda.get_device_name(i) for i in range(2)])
PY
```

## 5. Start the TP2 service

The following graph configuration follows the Hygon BW1000 CI matrix
(`tests/platforms/hygon.yaml`, `device_overrides.bw1000.llm`), so a local run
and a CI run start from the same engine settings.

```bash
docker exec --detach "$CONTAINER" /bin/bash -c '
  exec /flagos/bin/python -P -B -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL" --host 0.0.0.0 --port "$PORT" \
    --tensor-parallel-size 2 --max-model-len 4096 \
    --max-num-seqs 8 --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.85 --no-enable-prefix-caching \
    --compilation-config '\''{"cudagraph_mode":"FULL_AND_PIECEWISE"}'\'' \
    --cudagraph-capture-sizes 1 2 4 8 --max-cudagraph-capture-size 8 \
    > /tmp/vllm-server.log 2>&1
'
docker exec "$CONTAINER" tail -n 40 /tmp/vllm-server.log
curl --fail "http://127.0.0.1:$PORT/health"
```

Wait for model loading and graph capture to finish before sending requests.
For an eager run, replace the three graph-related options
(`--compilation-config`, `--cudagraph-capture-sizes`, and
`--max-cudagraph-capture-size`) with `--enforce-eager`.

### Why each non-default flag is set

The flags below are the only overrides; everything else stays at the vLLM
default. They fall into two groups: values the DCU forces, and values that
reproduce the measured gate workload. Remove or relax the second group when
you are not reproducing the gate.

| Flag | Applies to | Why it is set | Effect of changing it |
|---|---|---|---|
| `--tensor-parallel-size 2` | both models | Two DCUs, TP2 over vendor RCCL. The 35B MoE weights in bf16 exceed a single 64 GiB card, and the 27B leaves no usable KV space on one card. | Requires re-running with a matching card count; collectives must stay on RCCL. |
| `--gpu-memory-utilization 0.85` | both models | Keeps a 15% device margin for the host driver reservation and capture growth. This matters on this platform because `is_cuda_alike()` is `False`, so upstream's cudagraph memory estimator never runs and the KV cache would otherwise take the entire budget; the plugin subtracts its own fixed headroom of 4 GiB (never more than 30% of one card). 0.85 is the value the recorded runs used; the headroom, not the ratio, is the part the platform requires. | Raising it shrinks the margin below the recorded footprint and risks a HIP OOM during the first capture, which leaves DCU memory unreclaimable; lowering it cuts KV blocks and therefore the maximum context that fits. |
| `--cudagraph-capture-sizes 1 2 4 8` and `--max-cudagraph-capture-size 8` | graph runs only | Required on this platform, not optional tuning. vLLM 0.32 generates the table from `max_num_seqs`/`max_num_batched_tokens` (up to 512 tokens) before the platform hook runs, and every captured size costs DCU memory on top of the KV cache. The upstream estimator that would account for that never runs here (`is_cuda_alike()` is `False`), so an unconstrained table runs out of memory during the first capture and leaves DCU memory unreclaimable. Four entries cover the concurrency this recipe allows. | A larger table increases the capture footprint and can OOM during startup; a smaller one re-uses a bigger graph for small batches, which costs latency but not correctness. |
| `--max-model-len 4096` | both models | Gate workload constraint. The adaptation gate sends short text and image prompts, and 4096 was the limit used for the recorded results on two 64 GiB cards. | Longer limits consume more KV blocks per sequence and change the measured memory profile; re-measure before publishing numbers. |
| `--max-num-seqs 8` | both models | Gate workload constraint. The gate's concurrency scenario sends eight simultaneous requests, so eight sequences bound both the scheduler batch and the KV peak for the reported run. | Larger values raise concurrency and KV pressure; the `1 2 4 8` capture table then no longer covers every batch size. |
| `--max-num-batched-tokens 8192` | both models | Gate workload constraint. Caps one prefill step at 8192 tokens so a long prompt cannot spike activation memory beyond the budget the capture table assumes. | Raising it allows larger prefills at higher peak memory; lowering it splits prefills into more steps. |
| `--no-enable-prefix-caching` | both models | Gate workload constraint. The gate requests are independent, so caching would let later requests reuse blocks from earlier ones and shift both latency and memory numbers away from the recorded baseline. It also keeps the hybrid MoE case consistent with the V1 run, which must use `--mamba-cache-mode none`. | For a production workload with repeated prefixes, enabling it is the expected default; only the gate numbers assume it is off. |
| `--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'` | graph runs only | Both capture modes are exercised: piecewise graphs for prefill and decode, plus full graphs where the scheduler can replay a whole batch. This is the mode the recorded `PIECEWISE`/`FULL` capture counts refer to. | Other modes change which batches are replayed and therefore both latency and the capture footprint. |

Two rows are worth calling out because they are often mistaken for tuning. The
capture-size pair is **mandatory** on this platform: it is the only thing that
bounds graph-capture memory, because the upstream estimator does not run here.
`--gpu-memory-utilization 0.85` is the additional device margin the recorded
runs used and should be re-measured rather than copied blindly.
`--max-model-len`, `--max-num-seqs`, `--max-num-batched-tokens` and
`--no-enable-prefix-caching` exist only to reproduce the gate workload and can
be relaxed for real traffic.

## 6. Send a real chat request

```bash
curl --fail --show-error "http://127.0.0.1:$PORT/v1/chat/completions" \
  --header 'Content-Type: application/json' \
  --data "{
    \"model\": \"$SERVED_MODEL\",
    \"messages\": [{\"role\": \"user\", \"content\": \"What is 2 + 2?\"}],
    \"temperature\": 0,
    \"max_tokens\": 32,
    \"chat_template_kwargs\": {\"enable_thinking\": false}
  }"
```

Confirm HTTP 200 and generated text in `choices[0].message.content`. Health
and successful server startup alone do not verify model generation.
For image requests, send an OpenAI `image_url` content item containing a data
URI, or explicitly configure a local media path mounted into the container.

## DeepSeek-V3.2 / Xing4.1-Preview (sparse MLA / DSA)

DeepSeek-V3.2 uses MLA with DeepSeek Sparse Attention (DSA) and
`index_topk=2048`. On Hygon, vLLM 0.32's native `vllm._flashmla_C` extension
is not built in the empty vLLM wheel, so the plugin routes the DSA indexer, the
MLA cache operators and the sparse MLA prefill kernel to the FlagGems-vLLM
Triton implementations. Only a **BF16 KV cache** is supported. Quantized cache
formats (`fp8`, `fp8_ds_mla`, `nvfp4_ds_mla`, ...) are rejected during engine
configuration and attention-backend selection instead of failing at the first
attention call.

Use the same pinned image and host stack as above:

- Image:
  `harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl:v0.32.0-hygon-dev@sha256:748eb4bc174e77f7ed3bb6a3fe71a07fd0bf97c93c41dfdf3408e5f7de9436d7`
- Host driver: `6.4.2-V2.1.0`; vendor runtime: Ubuntu 24.04 / DTK 26.10
  (`/opt/dtk-26.10`); Python 3.12 (`/flagos`).
- Dependencies: PyTorch `2.13.0+dtk2610.2610261432.gefb4e1`, vLLM
  `0.32.0+flagos`, FlagGems `5.4.0`, FlagGems-vLLM `0.3.0.dev20261129`,
  FlagTree `0.7.1a1+hcu3.6`, NumPy `1.26.4`.
- Plugin revision: a checkout containing both the DSA indexer/MLA cache ops
  changes (PR #907) and the sparse MLA attention changes (this guide's PR
  #920). Install it into the running container exactly as in section 3:

```bash
docker exec "$CONTAINER" /bin/bash -c '
  git config --global --add safe.directory /plugin-src &&
  exec /flagos/bin/python -m pip install --no-build-isolation --no-deps /plugin-src
'
```

Create the container as in section 3 with the DCUs needed by the checkpoint.
The recorded BF16 `Xing4.1-Preview` deployment is a 285B MoE model on two
BW1000 nodes of eight 64 GiB cards each (TP8 × PP2, 16 DCUs total). Replace the
two-device flags in section 3 with the eight render nodes and
`CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` on each node, and keep
`TORCH_DEVICE_BACKEND_AUTOLOAD=0` with `FLAGCX_PATH` unset.

Launch one rank per node (set `NODE_RANK`, `MASTER_ADDR` and `MASTER_PORT` to
match the two-node job):

```bash
docker exec --detach "$CONTAINER" /bin/bash -c '
  exec /flagos/bin/python -P -B -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL" --host 0.0.0.0 --port "$PORT" \
    --trust-remote-code --dtype bfloat16 \
    --hf-overrides '\''{"model_type":"deepseek_v32","index_topk":2048}'\'' \
    --kv-cache-dtype auto \
    --distributed-executor-backend mp \
    --tensor-parallel-size 8 --pipeline-parallel-size 2 \
    --nnodes 2 --node-rank "$NODE_RANK" \
    --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
    --block-size 64 --max-model-len 16384 \
    --gpu-memory-utilization 0.92 \
    --max-num-batched-tokens 2048 --max-num-seqs 24 \
    --compilation-config '\''{"cudagraph_mode":"FULL_AND_PIECEWISE"}'\'' \
    --cudagraph-capture-sizes 1 2 4 8 16 24 \
    --max-cudagraph-capture-size 24 \
    > /tmp/vllm-server.log 2>&1
'
docker exec "$CONTAINER" tail -n 40 /tmp/vllm-server.log
curl --fail "http://127.0.0.1:$PORT/health"
```

For a single-node eight-card run, drop the `--pipeline-parallel-size`,
`--nnodes`, `--node-rank`, `--master-addr` and `--master-port` flags and size
`MODEL_PATH`/`--max-model-len` for that card memory. For an eager diagnostic
run, replace the compilation/capture flags with `--enforce-eager`.

### Why each non-default DeepSeek-V3.2 flag is set

| Flag | Why it is set | Effect of changing it |
|---|---|---|
| `--dtype bfloat16` | Hygon sparse MLA currently wires only the BF16 cache/kernel path, and the recorded checkpoint is BF16. | FP16 or quantized checkpoints need the unimplemented quantized MLA/KV-cache kernels. |
| `--trust-remote-code` and `--hf-overrides '{"model_type":"deepseek_v32","index_topk":2048}'` | The Xing4.1-Preview checkpoint config needs to resolve to the vLLM V3.2 sparse-MLA architecture with `index_topk=2048`. | Without V3.2/index_topk routing the model builds dense MLA or a different top-k path. |
| `--kv-cache-dtype auto` | Resolves to BF16 for a BF16 model and is the only supported sparse MLA KV-cache mode on HCU. | `fp8`, `fp8_ds_mla`, `nvfp4_ds_mla`, `float16` and other non-BF16 values raise `NotImplementedError` at startup. |
| `--distributed-executor-backend mp`, `--tensor-parallel-size 8`, `--pipeline-parallel-size 2`, `--nnodes 2` | The BF16 285B checkpoint does not fit on one node; the recorded deployment uses 16 × 64 GiB BW1000 cards across two nodes. | Changing the topology changes KV/weight memory per card and requires re-measuring the graph/headroom budget. |
| `--block-size 64` | Matches the DSA indexer/sparse MLA KV-cache block layout; the plugin also forces MLA block sizes to a multiple of 64. | Smaller block sizes are rewritten to 64 or are incompatible with the sparse MLA metadata. |
| `--max-model-len 16384` | Recorded production context for this model; the old 0.24 plugin 64K hard block is removed, but real-weight long-context behavior was not validated here. | Larger values consume more KV blocks and increase prefill/indexer memory; re-measure before enabling 64K+ contexts. |
| `--gpu-memory-utilization 0.92` | Recorded production value for the 16 × 64 GiB deployment. The plugin additionally reserves its fixed graph-capture headroom (4 GiB, capped at 30% of one card). | Raising it risks OOM during graph capture on HCU; lowering it reduces KV capacity. |
| `--max-num-batched-tokens 2048`, `--max-num-seqs 24` | Recorded C24 production workload; bounds prefill activation memory and the decode batch captured by the graph table. | Larger batches raise KV/activation pressure and require a matching capture table. |
| `--cudagraph-capture-sizes 1 2 4 8 16 24` and `--max-cudagraph-capture-size 24` | Hygon cannot use upstream's cudagraph memory estimator (`is_cuda_alike()` is `False`), so the capture table must be bounded explicitly and cover the configured `max_num_seqs=24`. | An unbounded/default table can exhaust DCU memory during the first capture; a smaller table reuses graphs for larger batches. |
| `--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'` | Enables full and piecewise graph replay. Upstream selects breakable CUDA graphs for V3.2; the Hygon V2 runner compatibility layer supplies the borrowed-storage `_C::weak_ref_tensor` CUDA kernel required by that path. | `--enforce-eager` disables graph capture/replay and is useful only for diagnostics. |

### DeepSeek-V3.2 validation status

| Item | Status on Hygon 0.32 |
|---|---|
| BF16 sparse MLA prefill/decode kernel | Validated on HCU. FlagGems `flash_mla_sparse_fwd` with the HCU tile (`BK=32, BH=64, num_warps=8, num_stages=1`) and `FLAGGEMS_FLASHMLA_SPARSE_TLE=0` matches a torch fp32 reference at `index_topk=2048` with variable `topk_length` and invalid (`-1` / `>= s_kv`) indices: prefill SQ=4 max output abs diff `8.8e-4`, decode SQ=1 `2.5e-4`, `max_logits`/`lse` abs diff `< 1e-6`; HQ=128 and DQK=512 variants also pass. |
| Tiny synthetic DeepSeek-V3.2 runtime | Validated on HCU with `load_format="dummy"`, `index_topk=2048`, 2 layers, 64 heads TP1 and 128 heads TP4 (local 32 heads padded to 64 by the upstream BF16 path): eager TP1, graph TP1 and graph TP4 prefill + decode + graph replay all generate; eager and graph runs produce the same token ids for identical prompts. The locked BF16 TP4 path calls the kernel with `out=None`; the wrapper's `out=` copy/return alias is covered separately with real torch tensors. |
| Real weights (`Xing4.1-Preview`, 285B BF16) | **Not validated in this revision/environment.** The command above records the production topology/settings; run a real-checkpoint preflight on the target nodes before relying on it. W8A8 checkpoints are likewise not validated on 0.32 and still depend on the quantized MLA path. |
| Quantized KV cache (FP8 / `fp8_ds_mla` / NVFP4) | **Not supported.** Rejected explicitly during configuration and attention-backend selection; BF16 `auto` is the only accepted resolved cache dtype. |
| DCP | **Not validated** for this sparse MLA path; keep `--decode-context-parallel-size 1`. |
| DBO / ubatch | **Not supported** on Hygon: upstream requires DeepEP/NIXL all-to-all backends, which Hygon does not provide. |
| Long sequences | The 0.24 plugin's `context <= 65536` hard block is removed and a tiny synthetic engine starts with `max_model_len=131072`; real-weight long-context (64K+) accuracy/performance was not validated here. |
| MTP speculative decoding | Not part of this validation; enable only after a separate check on the target checkpoint. |

## Build the CI image

Build the dev image on a Linux host with Docker:

```bash
bash docker/build.sh --platform hygon --target dev \
  --image-name harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl \
  --image-tag v0.32.0-hygon-dev
```

The [Dockerfile](../../docker/hygon/Dockerfile) uses FlagOS Runtime 2.3.0 as
the base for the `dev` and `test` targets. Its base stage removes `amdsmi`
and installs `vllm==0.32.0+flagos` from `flagos-pypi-hygon` and
`flaggems-vllm==0.3.0.dev20261129` from `flagos-pypi-daily`. The `dev` stage
adds development and test tools. Each pip install layer sets
`PYTHONPATH=/opt/triton` so pip can see the vendor Triton distribution.
The shell still selects FlagTree at runtime by default.

CI uses the pinned image shown above and the `flagcicd-hygon-dood-vllm032`
runner label from [`.github/configs/hygon.yml`](../../.github/configs/hygon.yml).
It forwards the runner's `CUDA_VISIBLE_DEVICES` value, selects V2 explicitly,
and disables Torch backend autoload for native RCCL.

## vLLM 0.32 implementation notes

1. **Use the Python 3.12 runtime.** This replaces the FlagOS 2.2 Python 3.10
   backport. The Dockerfile removes `amdsmi` because the CI host's
   `libamd_smi.so` lacks `amdsmi_get_gpu_enumeration_info`.
2. **Keep FlagGems-vLLM installed.** The `flaggems_vllm` package registers the
   FlagGems backend. Without it, dispatch falls back to `reference.torch`.
3. **Use upstream V2 in CI.** The FL plugin reports UVA as unavailable on
   Hygon so V2 uses upstream's explicit-copy `NonUvaBuffer` path.
   `VLLM_USE_V2_MODEL_RUNNER=0` selects the plugin's V1 `ModelRunnerFL` for
   manual compatibility testing.
4. **Blacklist `zeros` / `zero_` in the Hygon dispatch policy.** FlagGems'
   Triton zero kernels pass the element count as int32, so zeroing the multi-GB
   KV-cache backing buffer (`> 2**31` int8 elements) fails with
   `Triton Error [HIP]: invalid argument`. The native ATen memset is used
   instead (`torch.zeros` lowers to `empty` + `zero_`).
5. **Guard the accelerator fallback.** The Hygon patch fills in
   `torch.accelerator.get_memory_info` with `torch.cuda.mem_get_info` only
   when the installed torch lacks the method, as in the earlier DTK 26.04
   Torch 2.9 image.
6. **Filter IR-op providers per operator.** 0.32 asserts that every provider in
   the priority list is registered for that op. The Hygon patch keeps `vllm_c`
   only for operators that register it and falls back to `native` for the rest.
7. **Bound graph-capture memory.** 0.32 generates the capture table from
   `max_num_seqs`/`max_num_batched_tokens` (up to 512 tokens) before the
   platform hook runs, and Hygon DCUs report `is_cuda_alike() == False`, so the
   upstream graph-memory estimator never runs and the KV cache takes the whole
   budget. The plugin reserves a fixed 4 GiB of graph headroom, clamped to 30%
   of the DCU budget so a smaller card is never starved, but it does not resize
   the table: pass `--cudagraph-capture-sizes` together with
   `--max-cudagraph-capture-size` whenever graph mode is on. An unconstrained
   table does not fit in that headroom.

Runtime removals that the plugin had to drop (0.32 has no replacement):

- XD-RoPE (`XDRotaryEmbedding`, `supports_xdrope`, `uses_xdrope_dim`).
- Legacy routed-experts capture (`RoutedExpertsLists` / `RoutedExpertsTensors`);
  0.32 reports routed experts through `AuxOutputConfig`, and
  `enable_return_routed_experts` is currently a warning no-op in the FL runner.
- Sequence-parallel collective fusion (`PassConfig.enable_sp`) and the
  residual-scattered-for-SP padding.
- kv-connector uniform KV cache (`use_uniform_kv_cache` /
  `allocate_uniform_kv_caches`); KV cache allocation now delegates to 0.32's
  `allocate_kv_cache` (single backing buffer plus per-layer views).
- `get_total_cp_world_size`, `InputBatch(kernel_block_sizes)`,
  `MultiModalRegistry.get_dummy_mm_inputs` / `supports_multimodal_inputs`,
  `_reshape_kv_cache_tensors`, `_seq_lens_cpu` on `CommonAttentionMetadata`.

## Validation scope

- **Runtime 2.3.0 CI image** (`sha256:748eb4bc174e…`).
  [PR #846](https://github.com/flagos-ai/vllm-plugin-FL/pull/846) records a
  BW1000 device smoke test and the dispatch unit suite with 839 passed and
  146 skipped. See the PR checks for CI status on the current runner.
- **Earlier FlagOS 2.2 image** (`sha256:558066eb6677…`).
  [PR #711](https://github.com/flagos-ai/vllm-plugin-FL/pull/711) records
  the earlier BW1000 and BW1101 service and adaptation-gate acceptance.
  Those runs used DTK 26.04, the `0.32.0+empty` wheel, and RCCL 2.22.3.
  [PR #576](https://github.com/flagos-ai/vllm-plugin-FL/pull/576) covers the
  superseded vLLM 0.28 line.

## Troubleshooting

- **Imported vLLM is an older release:** use the image's Python environment and check
  `vllm.__file__`. Remove conflicting `PYTHONPATH` or source mounts; verify both
  distribution and runtime versions with the check above.
- **No DCUs or the wrong pair:** recheck host render-node mapping, permissions,
  and current ownership. Confirm that the isolated container sees exactly two
  logical devices before serving.
- **HIP compiler or shared-library errors:** start Bash in the container,
  run `compiler` to check the active compiler, and verify the DTK 26.10
  paths and the host `/opt/hyhal` mount.
- **Text works but visual answers are wrong:** use the plugin revision containing
  the Hygon vision SDPA fix. That fix makes Q/K/V contiguous after transpose and
  pads head dimension 72 to 128 while preserving the original attention scale.
  Keep the default dispatch policy rather than adding manual operator exclusions.
