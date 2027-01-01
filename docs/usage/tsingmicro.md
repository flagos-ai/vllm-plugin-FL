# Tsingmicro TXDA with vLLM 0.32.0

This backend targets TX8110/TXDA 81 devices with the vendor `torch_txda`, Triton,
FlagGems and FlagCX stack. The plugin base is `0.5.0-dev`; install a checkout
containing the TXDA 0.32 adaptation described here.

## Execution scope

- The FL/V1 model runner is the default at every tensor-parallel size. The
upstream V2 runner is supported with `VLLM_USE_V2_MODEL_RUNNER=1` and the
adaptations in `vendor/txda/patches/`; both are validated with
`--enforce-eager`. Decode graph capture (`cudagraph_mode` `FULL_DECODE_ONLY`)
is validated for Qwen3.6-27B and Qwen3.6-35B-A3B; see the graph command in
the adaptation gate section below.
- Multi-device execution, including the TP8 examples below, requires a valid
`FLAGCX_PATH`. Native TCCL remains the single-device fallback.
- Prefill and decode context parallel sizes must both be 1.
- Speculative decoding is unsupported because the fused speculative Mamba
state-copy path is not available on TXDA. Omit `--speculative-config`.
- Attention runs through the FlagGems TSINGMIC attention kernel
(`AttentionFLBackend`, `flag_gems.flash_attn_varlen_func`); MLA uses
`MLAFLBackend`. Sparse attention is unsupported.
- Normalization (`rms_norm`) uses a pure-torch fallback
(`vendor/txda/impl/normalization.py`): the FlagGems Triton kernel exceeds
the TXDA shared-memory limit.
- MoE uses the FlagGems TX81-native compact-grouped MoE fast path in
`TritonExpertsFL`; the generic Triton `fused_moe_kernel` (tl.dot) produces
wrong values on TXDA.
- Memory-movement ops (copy/cat/index_select/...) are kept on TXDA-native
kernels via `flagos_blacklist` in `tsingmicro.yaml`; compute ops
(mm/rms_norm/attention/rotary/moe) go through FlagGems.
- Validation covers Qwen3.6-27B and Qwen3.6-35B-A3B at TP4 in both eager and
`FULL_DECODE_ONLY` decode-graph modes (five scenarios and 26 requests per
model and mode). The command examples below use bounded smoke-test settings,
not recommended production capacity limits.



## Reference environment

The starting image comes from the 2026-11-30 vLLM 0.32.0 inference record:

```text
 harbor.baai.ac.cn/plugin/flagos2.3-tsingmicro001-gems5.5.0-treenone-triton3.7.0-cx0.1.0-plugin0.5.0-vllm0.32.0-cp312-pt211-x64-v5.6.3.1223:20261229
```


| Component     | Reference image                 |
| ------------- | ------------------------------- |
| Driver        | V5.6.3.1223                     |
| Python        | 3.12                            |
| PyTorch       | 2.13.0+cpu with torch_txda      |
| torch_txda    | 0.1.0+20261109.4367a021         |
| Triton        | 3.7.1+git7ea4b5be               |
| FlagGems      | 5.5.0.dev1+g5296a32ed.d20261124 |
| FlagGems-vLLM | 0.3.0.dev1                      |
| FlagCX        | 0.1.0, TXDA vendor build        |
| Target vLLM   | 0.32.0, empty build             |


Keep the image's vendor PyTorch, `torch_txda`, Triton, FlagGems and FlagCX
packages when installing the target vLLM and plugin. The standard CUDA wheels do
not provide the TXDA runtime. `flaggems-vllm` is a separate shared operator
provider required by the current plugin; install it using the repository's
pinned installer below.

## Validated 0.32 stack

The reference image above is the prebuilt base image used for the validation
runs; its bundled vendor runtime is the starting point, and the validated 0.32
software stack below was installed on top of it. Starting from that base image
reaches this stack only if you also upgrade `FlagGems`; the base image's
bundled reference environment predates the 0.32 code paths that matter here
(the compact MoE gate and the capture-safe rewrites), which expect `5.5.0` or
newer. The installation steps under "Install the target software" below call
out the extra `flag-gems` upgrade that the pinned provider installer does not
perform.


| Component              | Validated version                                                                                                      |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| vLLM                   | `0.32.0+empty` (source tag `v0.32.0`)                                                                                  |
| Triton                 | `3.7.1+git7ea4b5be`                                                                                                    |
| FlagGems               | `5.5.0.dev1+g5296a32ed`                                                                                                |
| FlagGems-vLLM          | `0.3.0.dev1`                                                                                                           |
| torch                  | Vendor TXDA build, `2.13.0+cpu`                                                                                        |
| torch_txda             | `0.1.0+20261109.4367a021`                                                                                              |
| FlagCX                 | `0.1.0`, TXDA vendor build                                                                                             |
| Host driver / firmware | `V0.33777.1` (runtime/ML library/SMI `V0.33777.1.01`)                                                                  |
| Model runner           | FL/V1 (`VLLM_USE_V2_MODEL_RUNNER=0`) by default; the upstream V2 runner is supported with `VLLM_USE_V2_MODEL_RUNNER=1` |


Two stack properties the code depends on:

- The MoE fast path is reached only through the *published* FlagGems-vLLM entry
point `flaggems_vllm.fused_experts_impl`; the plugin does not import FlagGems'
private `runtime.backend._tsingmicro` tree. The gate is capability-based: if
the provider exports that symbol the fast path is used, otherwise it logs a
warning and rejects the configuration before any compute (the generic Triton
`tl.dot` kernel produces wrong values on TXDA, so there is no silent fallback).
- `rms_norm` runs on the reference implementation; the FlagGems Triton kernel
cannot run on TXDA (shared-memory limit), so `tsingmicro.yaml` selects the
vendor entry before any compute rather than relying on error fallback.

Non-default settings used by the examples below:

- `--kv-cache-memory-bytes`: TXDA cannot profile peak allocation safely, so the
KV budget is set explicitly instead of being derived from
`--gpu-memory-utilization`.
- `--max-num-seqs` / `--max-num-batched-tokens`: bounded to keep the smoke tests
small; raise them for production capacity.



## Create an isolated container

Run on a TXDA host with the driver installed and model files already available
under `/models/Qwen`. Set `plugin_checkout` to the adapted plugin checkout.
Use a dedicated task directory and container name.

```bash
plugin_checkout=/path/to/vllm-plugin-FL
task_root=/root/tsingmicro-vllm-028
mkdir -p "$task_root/outputs"
docker run -d --init --name codex-tsingmicro-028 --network host --ipc=host --privileged \
  -v /dev:/dev -v /sys:/sys -v /lib/modules:/lib/modules \
  -v /models:/models:ro \
  -v "$plugin_checkout:/work/vllm-plugin-FL" \
  -v "$task_root:/work/task" \
  -w /work/vllm-plugin-FL \
   harbor.baai.ac.cn/plugin/flagos2.3-tsingmicro001-gems5.5.0-treenone-triton3.7.0-cx0.1.0-plugin0.5.0-vllm0.32.0-cp312-pt211-x64-v5.6.3.1223:20261229 \
  tail -f /dev/null
```

Put installation and inference commands in scripts under `$task_root`, then run
them through host `tmux` with `docker exec`. This keeps long jobs alive if SSH
disconnects and writes logs into the dedicated output directory.

## Install the target software

Save this as `$task_root/setup.sh` on the host:

```bash
#!/usr/bin/env bash
set -euo pipefail
cd /work/task
git clone --depth 1 --branch v0.32.0 https://github.com/vllm-project/vllm.git vllm-0.32.0
VLLM_TARGET_DEVICE=empty python -m pip install \
  --no-build-isolation --no-deps ./vllm-0.32.0
# Align the vLLM 0.32 Python requirements missing from this exact base image.
python -m pip install --no-deps \
  compressed-tensors==0.17.0 llguidance==1.7.6 fastapi==0.136.3
# The reference image carries FlagGems 5.4.0.dev708; the 0.32 code paths need
# 5.5.0+. Upgrade it against the image's own torch/Triton before installing the
# plugin (the pinned provider installer below does NOT touch flag-gems).
python -m pip install --no-deps --no-build-isolation \
  "flag-gems @ git+https://github.com/FlagOpen/FlagGems.git@v5.5.0.dev1"
cd /work/vllm-plugin-FL
python -m pip install --no-build-isolation --no-deps -e .
python .github/scripts/install_flaggems_vllm.py
python -m pip show vllm vllm-plugin-fl torch torch-txda triton flag-gems flaggems-vllm
```

Launch it on the host:

```bash
tmux new-session -d -s txda-032-setup \
  "docker exec codex-tsingmicro-028 bash -lc 'bash /work/task/setup.sh' >'$task_root/outputs/setup.log' 2>&1"
tmux capture-pane -t txda-028-setup -p
tail -n 80 "$task_root/outputs/setup.log"
```

Use `bash -lc` for Python and inference commands in this image. Its login
profile supplies `TX8_DEPS_ROOT`, LLVM paths and dynamic-library paths required
by `torch_txda`; invoking Python with a plain `docker exec` does not load them.

The FlagGems-vllm installer pins release `v0.2.0` at commit
`b5c2c2249319277ccda4d41aa0f65164bd9b2a19`, installs that package with
`--no-deps --no-build-isolation`, and checks that the vendor runtime versions
remain unchanged. It installs missing Python support packages separately.

That installer only covers FlagGems-vLLM. `FlagGems` itself (`flag-gems`) is a
separate package that the script deliberately leaves untouched, so the install
above does **not** by itself produce the validated stack: the 0.24 reference
image carries `5.4.0.dev708`, which the 0.32 code paths reject for the compact
MoE gate. To reach the versions in the table, upgrade `flag-gems` to
`5.5.0.dev1` (or a newer 5.5.0 build) against the same torch/Triton the image
ships, then re-run the plugin install. Verify with
`python -m pip show flag-gems flaggems-vllm` before launching a server.

## Optional: build the FlagTree compiler instead of stock Triton

The reference image above ships stock Triton (a `treenone` image). To run the
FlagTree compiler instead, build it from source. Use the official builder image
rather than a public LLVM tarball: FlagTree's build requires `clang++` on `PATH`
at the exact LLVM revision pinned in `cmake/llvm-hash.txt`, and the public
prebuilt LLVM packages do not ship `clang`. Building with a different clang
links cleanly and then fails at import with `undefined symbol` errors such as
`llvm::TargetInstrInfo::getRegClass`, because the C++ ABI does not match.

```bash
docker run -d --name flagtree-build --privileged \
  -v /root/ft-build:/work/task \
  harbor.baai.ac.cn/flagos-dev/flagtree-builder-tsingmicro:2.3.0 tail -f /dev/null
```

The builder image supplies the matching toolchain at
`/root/.flagtree/tsingmicro/tsingmicro-llvm22` (clang 22 at the pinned revision)
plus `tx8_deps`. Two gaps have to be filled by hand, and the container has no
outbound network, so stage these from the host first:


| Gap                   | Why                                                       | What to stage                                                          |
| --------------------- | --------------------------------------------------------- | ---------------------------------------------------------------------- |
| `flir`, `FlagPrism`   | cloned by `setup.py`; required for the tsingmicro backend | clone both into one directory, pass it as `FLAGTREE_OFFLINE_BUILD_DIR` |
| nlohmann/json headers | required, fetched over the network otherwise              | unpack `include.zip` from json `v3.11.3`, pass it as `JSON_SYSPATH`    |
| no `python` on `PATH` | image provides `python3` only                             | call `python3` explicitly                                              |
| `pybind11` missing    | metadata generation fails before compiling                | `pip install pybind11` into the builder                                |


```bash
# inside the builder container
L=/root/.flagtree/tsingmicro/tsingmicro-llvm23
export LLVM_SYSPATH="$L" LLVM_INCLUDE_DIRS="$L/include" LLVM_LIBRARY_DIR="$L/lib"
export PATH="$L/bin:$PATH" CC="$L/bin/clang" CXX="$L/bin/clang++"
export FLAGTREE_BACKEND=tsingmicro
export TX8_DEPS_ROOT=/root/.flagtree/tsingmicro/tx8_deps
export TRITON_OFFLINE_BUILD=ON              # must be "ON"; "1" is ignored
export FLAGTREE_OFFLINE_BUILD_DIR=/work/task/offline   # holds flir/ and FlagPrism/
export JSON_SYSPATH=/work/task/json
export MAX_JOBS=48
cd /work/task/FlagTree && python3 -m pip install --no-build-isolation --no-deps .
```

Verify the artifact before using it — a successful build is not sufficient:

```bash
nm -D /usr/local/lib/python3.10/dist-packages/triton/_C/libtriton.so \
  | grep '^ *U ' | grep -c llvm      # must be 0
cd /tmp && python3 -c "import triton; print(triton.__version__)"
```

Run that import from a writable directory. The tsingmicro backend's logger opens
`tsingmicro_launch.log` relative to the current directory during
`import triton.backends.tsingmicro`, so importing from a read-only path aborts
with `OSError: [Errno 30] Read-only file system`. This happens inside the package
import, so it cannot be worked around from plugin code — keep the working
directory writable, and do not mount the plugin checkout read-only as the
container's working directory.

To use the result, copy `triton/`, `flagtree/` and the `flagtree-*.dist-info`
directory from the builder's `dist-packages` into the serving container.

### Supported scope under FlagTree

FlagTree has been exercised with FlagGems `main` on TX8110 and is **not** at
parity with the stock-Triton configuration. What was verified:


| Case                                            | Status                                               |
| ----------------------------------------------- | ---------------------------------------------------- |
| Build, import, tsingmicro backend load          | works                                                |
| Single-device FlagGems operators                | works                                                |
| TP2 server startup and single-request inference | works                                                |
| TP2 multi-request inference                     | fails: corrupted `logits_indices` → `IndexError`     |
| TP4 / TP8 startup                               | fails: hang, or `HPGR: failed to submit compute job` |


Use `--enforce-eager` as everywhere else on TXDA. For multi-request or
multi-device serving, use the stock-Triton configuration until the upstream
issues are resolved: FlagTree
[#1485](https://github.com/flagos-ai/FlagTree/issues/1485),
[#1486](https://github.com/flagos-ai/FlagTree/issues/1486) and
[#1491](https://github.com/flagos-ai/FlagTree/issues/1491).

## Configure the runtime

Save the following as `$task_root/env.sh`. The FlagCX root shown here is the
working path in the reference image; update it for another vendor image. The
image's inherited `FLAGCX_PATH` may point at an obsolete directory.

```bash
export FLAGCX_PATH=/home/secure/260604163331/flagcx
test -f "$FLAGCX_PATH/plugin/interservice/flagcx_wrapper.py"
test -f "$FLAGCX_PATH/build/lib/libflagcx.so"
export LD_LIBRARY_PATH="$FLAGCX_PATH/build/lib:${LD_LIBRARY_PATH:-}"
export GEMS_VENDOR=tsingmicro
export VLLM_PLUGINS=fl
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=30
export TXDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export FL_BACKEND=tsingmicro
export FL_MODEL_BASE_PATH=/models
```

The plugin uses `TXDA_VISIBLE_DEVICES` for logical-to-physical device mapping.
Set the list to the allocated devices before starting the engine.

### TXDA-specific plugin switches

These two variables only affect the TXDA backend; both default to the value the
validated stack was tested with, so leave them unset unless you are debugging.


| Variable                         | Default     | Effect                                                                                                                                                                                                                   | When to change it                                                                                     |
| -------------------------------- | ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------- |
| `VLLM_FL_TXDA_AUX_STREAM`        | unset (`0`) | Unset: `aux_stream()` returns `None`, so vLLM's shared-expert/router overlap runs synchronously on the current stream (same as MUSA). Set to `1`: returns a dedicated `torch.txda.Stream`, restoring CUDA-style overlap. | Only on a MoE model after verifying the overlap produces correct output; not covered by the TP8 gate. |
| `VLLM_FL_TXDA_NOOP_DEVICE_GUARD` | unset (`1`) | `1`: replaces `torch.txda.device` / `_exchange_device` with the skip-if-already-current guard needed for graph capture. `0`: keeps the upstream guard verbatim.                                                          | Set `0` only if you hit a cross-device bug; the capture path assumes the default.                     |


Both are read at worker start; changing them requires a restart. There is no
inference-time override.

Use `--shutdown-timeout 60` for manual servers and send SIGTERM to the API
server first. Allow at least 90 seconds for its shutdown before forcing owned
worker processes to exit. The vLLM default of zero immediately kills the engine
and workers, bypassing communicator cleanup. `--init` in the container example
also reaps any orphaned child processes.

TXDA communicator teardown explicitly disables further collectives and aborts
the underlying TCCL communicator, waiting at most five seconds. Abort failure or
timeout is logged. The vendor Abort API does not release all FlagCX host
bookkeeping, so this is not a guarantee of complete resource reclamation or safe
in-process reinitialization. Other backends retain their existing teardown.

Set `NCCL_P2P_DISABLE=1` for multi-device runs. Without it, FlagCX warmup can
hot-spin in `stream.synchronize()` and never complete: the ranks all reach
distributed init, one worker burns CPU indefinitely and the server never becomes
ready. This was reproduced on the reference host at TP8, and setting the variable
fixed it; the TP8 gate results below were produced with it set. It selects socket
transport, is process-local, and is not forced by the plugin. Verify successful
collectives on every allocated rank before starting a model.

Chip selection also matters on a multi-card host. `TXDA_VISIBLE_DEVICES` groups
are not interchangeable: on the reference host, some groups complete the gate
while others fail at the first kernel submission with
`HPGR: failed to submit compute job: Connection timed out`. A per-chip
`torch.empty` check is not sufficient to tell them apart — validate the group you
intend to serve on with a short TP2 startup before committing to a long run.

An explicit `--kv-cache-memory-bytes` takes priority over the legacy
`VLLM_TXDA_KV_CACHE_SIZE` environment variable. If neither is set, TXDA retains
its 20 GiB fallback budget and skips unsafe peak-memory profiling.

## Run a bounded smoke test

There is no Tsingmicro CI runner, so this adaptation adds no platform test
configuration. Validate manually against a server. Put the command below after
`source /work/task/env.sh` in a script and launch it through the same host
`tmux` pattern. Run one hardware job at a time in the isolated container.

```bash
vllm serve /models/Qwen/Qwen3.6-27B \
  --served-model-name qwen --host 127.0.0.1 --port 8099 \
  --shutdown-timeout 60 \
  --tensor-parallel-size 8 --enforce-eager --trust-remote-code \
  --disable-custom-all-reduce --max-model-len 1024 \
  --max-num-batched-tokens 1024 --max-num-seqs 2 \
  --kv-cache-memory-bytes 134217728
```

Then query the local endpoint:

```bash
curl http://127.0.0.1:8099/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
```



## Adaptation acceptance gate

Use the original cases in `tools/adaptation-gate-cases` for acceptance, in
addition to the bounded smoke check above. This delivery covers Qwen3.6-27B
and Qwen3.6-35B-A3B: five scenarios and 26 requests per model and mode.
The cases include a detailed answer with a 512-token budget, OCR, eight
concurrent text requests, eight concurrent image requests, and eight mixed
requests. Preserve the original budgets, image fixtures and quality assertions.

For each model, use the following eager server configuration in a host tmux
job. The gate README permits a custom serve command. Set `MODEL_PATH` to
`/models/Qwen/Qwen3.6-27B` or `/models/Qwen/Qwen3.6-35B-A3B`, and set `PORT`
to an unused port. This is the validated TP4 eager configuration; keep the
selected device list in `env.sh`.

```bash
source /work/task/env.sh
export TXDA_LAUNCH_KERNEL_SYNC=0
export VLLM_FL_USE_FLAGGEMS_ATTN=1
export MODEL_PATH=/models/Qwen/Qwen3.6-27B
export PORT=18280
cd /work/vllm-plugin-FL/tools/adaptation-gate-cases
vllm serve "$MODEL_PATH" \
  --served-model-name "$MODEL_PATH" --host 127.0.0.1 --port "$PORT" \
  --shutdown-timeout 60 \
  --tensor-parallel-size 4 --enforce-eager --trust-remote-code \
  --max-model-len 32768 --gpu-memory-utilization 0.90 \
  --mm-encoder-tp-mode data --mm-processor-cache-gb 0 \
  --allowed-local-media-path "$PWD/images"
```

In another host tmux job with the same model and port, run the original test
script inside the same container so that local image paths resolve:

```bash
cd /work/vllm-plugin-FL/tools/adaptation-gate-cases
MODEL_PATH=/models/Qwen/Qwen3.6-27B PORT=18280 \
  REQUEST_TIMEOUT=7200 SERVICE_TIMEOUT=1800 \
  RESULTS_DIR=/work/task/outputs/adaptation-gate bash ./run_test.sh
```

For the graph run, start the server on a different port without
`--enforce-eager`, at TP4, and pass the `FULL_DECODE_ONLY` capture settings:

```bash
source /work/task/env.sh
export TXDA_LAUNCH_KERNEL_SYNC=0
export MODEL_PATH=/models/Qwen/Qwen3.6-27B
export PORT=18281
cd /work/vllm-plugin-FL/tools/adaptation-gate-cases
vllm serve "$MODEL_PATH" \
  --served-model-name "$MODEL_PATH" --host 127.0.0.1 --port "$PORT" \
  --shutdown-timeout 60 \
  --tensor-parallel-size 4 --trust-remote-code \
  --max-model-len 32768 --gpu-memory-utilization 0.90 \
  --compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32],"cudagraph_mm_encoder":false}' \
  --mm-encoder-tp-mode data --mm-processor-cache-gb 0 \
  --allowed-local-media-path "$PWD/images"
```

Then run the gate tests against that service on the graph port:

```bash
cd /work/vllm-plugin-FL/tools/adaptation-gate-cases
MODEL_PATH=/models/Qwen/Qwen3.6-27B PORT=18281 \
  REQUEST_TIMEOUT=7200 SERVICE_TIMEOUT=1800 \
  RESULTS_DIR=/work/task/outputs/adaptation-gate-graph bash ./run_test.sh
```

The graph command matches the validated TP4 configuration. `FULL_DECODE_ONLY`
captures decode graphs for batch sizes `[1,2,4,8,16,32]` while leaving prefill
and the multimodal encoder eager; `cudagraph_mm_encoder=false` keeps the vision
encoder out of capture so each request's image shapes are not re-captured.
`mode=NONE` disables `torch.compile` because the TXDA backend runs eager for
compile. `--mm-encoder-tp-mode data` runs the vision tower data-parallel across
the four TP ranks (each rank hosts the full vision weights and processes its
share of the batch) instead of splitting vision weights; this is the mode used
by all recorded Qwen3.6-27B/35B-A3B gate runs. `--mm-processor-cache-gb 0`
disables the multimodal processor host cache so every request exercises the
uncached preprocessing path within the bounded gate memory budget.

The validation runs used a TXDA 81 host (`TX8110-256-00`, 32 chips) with
driver/firmware `V0.33777.1`, runtime/ML library/SMI `V0.33777.1.01`
(Ubuntu 22.04.5). Installed software: vLLM `0.32.0+empty` (tag `v0.32.0`),
`torch_txda 0.1.0+20261109.4367a021`, vendor `torch 2.13.0+cpu`, Triton
`3.7.1+git7ea4b5be`, FlagGems `5.5.0.dev1+g5296a32ed`, FlagGems-vLLM
`0.3.0.dev1`, FlagCX `0.1.0`. The prebuilt base image used was
`harbor.baai.ac.cn/plugin/flagos2.3-tsingmicro001-gems5.5.0-treenone-triton3.7.0-cx0.1.0-plugin0.5.0-vllm0.32.0-cp312-pt211-x64-v5.6.3.1223:20261229`;
the validated 0.32 stack above was installed on top of that base image with the
steps in "Install the target software" (the base image alone still carries the
reference vendor packages, not the upgraded vLLM/FlagGems/plugin tree).

`TXDA_LAUNCH_KERNEL_SYNC=0` disables the reference image's per-kernel debug
synchronization. The longer request timeout changes waiting time only. Keep
`MAX_TOKENS` unset so that the original 512/128-token request budgets apply.
Use LF line endings for the shell scripts on Linux; a Windows CRLF checkout
cannot be executed directly by Bash.

## Validation status

The following are historical eager results on TX8110 with the reference vendor
packages and vLLM `0.28.0+empty`, built from upstream tag commit
`2cf0a6915ce544dc493a0990f2ea38d81601128a`. Each row is one complete original
five-scenario run with unchanged 512/128-token budgets, fixtures and assertions.
Both used TP8, the default asynchronous scheduler, 4096-token context, at most
eight sequences, a 512-token scheduling batch and 1 GiB of KV cache per worker.


| Model           | Historical snapshot | Scenarios | Requests   |
| --------------- | ------------------- | --------- | ---------- |
| Qwen3.6-27B     | R6d eager           | 5/5 PASS  | 26/26 PASS |
| Qwen3.6-35B-A3B | R9 eager            | 5/5 PASS  | 26/26 PASS |


These historical runs total **10 scenarios and 52 requests**. On the
`0.5.0-dev` TXDA follow-ups, the adaptation gate passed in both eager and graph
mode (`FULL_DECODE_ONLY`, `cudagraph_capture_sizes` `[1,2,4,8,16,32]`,
`cudagraph_mm_encoder=false`) for both models at TP4: 5/5 scenarios and 26/26
requests per model and mode, with no NPU fault events. A fixed single-request
eager-vs-graph comparison on the gate `text_single` and `image_single` inputs
(TP4, concurrency 1, `temperature=0`, `ignore_eos=true`, prefix caching
disabled; text values are steady-state after one warmup request, image values
are the first cold request on a fresh server because back-to-back image
requests showed a device-state decode slowdown) measured:


| Model           | Case (prompt / output tokens) | Mode  | TTFT (s) | TPOT (ms) | E2E (s) | Output tok/s |
| --------------- | ----------------------------- | ----- | -------- | --------- | ------- | ------------ |
| Qwen3.6-27B     | text_single (65 / 32)         | graph | 6.59     | 2266.35   | 76.85   | 0.416        |
| Qwen3.6-27B     | text_single (65 / 32)         | eager | 7.49     | 4758.13   | 154.99  | 0.206        |
| Qwen3.6-27B     | image_single (1062 / 16)      | graph | 180.30   | 2400.42   | 216.31  | 0.074        |
| Qwen3.6-27B     | image_single (1062 / 16)      | eager | 183.54   | 5958.95   | 272.92  | 0.059        |
| Qwen3.6-35B-A3B | text_single (65 / 32)         | graph | 3.85     | 1888.94   | 62.41   | 0.513        |
| Qwen3.6-35B-A3B | text_single (65 / 32)         | eager | 5.66     | 2601.93   | 86.32   | 0.371        |
| Qwen3.6-35B-A3B | image_single (1062 / 16)      | graph | 162.67   | 2045.71   | 193.35  | 0.083        |
| Qwen3.6-35B-A3B | image_single (1062 / 16)      | eager | 193.87   | 3250.03   | 242.62  | 0.066        |


The merged R12 candidate passed
458 CPU regression tests in the reference environment; 17 tests were skipped
under their original conditions (475 collected, pytest exit code 0). This CPU
result does not constitute a rerun of the historical hardware requests.


| Historical snapshot | Candidate archive SHA256                                           |
| ------------------- | ------------------------------------------------------------------ |
| R6d                 | `ab6df28db9181968848db71a7093a6197ccf62f112b13d9b2a190994fa81943e` |
| R9                  | `d44944533f73613d3cce500dd2bfec41c13e2f17ba5a0360428db894a6093fb7` |


R6d selected add/mul for Dense; the R9 MoE run used the additional four MoE
selectors listed in the backend configuration. The conservative dispatch
selection follows device failures observed with broader generic FlagGems
replacement. The recorded passes establish correctness for those runs, without
a throughput or production-capacity guarantee.

The Dense eager receipt originally recorded Windows checkout hashes for five
Python files whose executed copies used LF. The corrected audit preserves the
original receipt and verifies the actual archived files: the Python bytes match
the baseline Git blobs, their ASTs and assertions are unchanged, and all image
fixtures are byte-identical. The corrected summary supports the result above.

The R9 MoE eager run completed normal worker shutdown with 16 successful native
Abort calls and no forced worker kill. Separate lifecycle checks also verified
bounded teardown, including a delayed peer. These results do not establish
recovery of stalled devices or complete SDK resource release.

Keep the reference vendor PyTorch, torch_txda, Triton, FlagGems and FlagCX
versions. This adaptation adds no Tsingmicro hardware CI job; skipped GitHub
workflows are not hardware test passes.