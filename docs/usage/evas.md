# EVAS LPU Deployment Guide

Run an OpenAI-compatible vLLM service on EVAS LPUs (`evas` backend) using a
prebuilt FlagOS application image and this plugin. Validated targets are
`Qwen3.6-27B` / `-FP8` and `Qwen3.6-35B-A3B` / `-FP8` (hybrid GatedDeltaNet + GQA
checkpoints) at TP1 (FP8) and TP4 (FP8 and bf16) on a four-card host with
`ENABLE_DOUBLE_DIE=1`.

## Deployment stack

Runtime libraries come from the prebuilt image and are reused unchanged.
`vllm-plugin-fl` is also preinstalled in the image; install a newer revision of
it only when the image's built-in version does not match the commit you want to
run (section 3 checks this for you). Serving uses the image's `vllm-serve`
wrapper and tests reuse `tools/adaptation-gate-cases/` from this repository, so
no extra scripts or image builds are needed.

`IMG` is a shell variable holding the image tag (or digest) to run. The value
below is the release image tag used for the recorded acceptance runs; to run a
different tag or digest published by the platform team, change only this line
and re-run the section 3 version check and the acceptance runs:

```bash
export IMG="harbor.baai.ac.cn/flagos-app/vllm0.32.0-evas-e200-0.2.6.65:2.3.0rc1-0.5.0rc1_ge95a7fc.d20261226"
```

For exact bitwise image reproduction you can append `@sha256:<digest>` to the
repository name in `IMG` instead of using a tag. On offline / `docker load`
hosts, keep `IMG` as the **tag**: `docker load` registers the tag but may not
register a `RepoDigest`, and an `@sha256:...` reference makes Docker pull over
the network.

Built on `harbor.baai.ac.cn/flagos-runtime/flagos-runtime-evas-e200-0.2.6.65:2.3.0rc1`,
published from [`flagos-ai/build-infra`](https://github.com/flagos-ai/build-infra)
([release page](https://flagos-ai.github.io/release-info/runtime/evas-e200-0.2.6.65/)).
The `-evas-e200` part of the tag is the SDK bundle label; the example image
tag above runs on four-card E100 servers with host driver `2.0.4`.

### Components inside the base image

Links point to upstream repositories for reference. `apache-tvm-ffi` is the distribution
providing the `tvm_ffi` package; the table reports what is actually installed in the image.

| Component | Version in image | Upstream source |
|---|---|---|
| EVAS SDK runtime | `epoch-evas_e200_sdk_ubuntu2204_x86_0.2.6.65_sp8` (`/opt/evas`) | [Release Info](https://flagos-ai.github.io/release-info/runtime/evas-e200-0.2.6.65/) |
| Python | `3.10.20` (`/flagos` virtualenv) | [python.org](https://www.python.org/downloads/release/python-31020/) |
| vLLM | `0.32.0+flagos` | [vllm-project/vllm](https://github.com/vllm-project/vllm) |
| `vllm-plugin-fl` | `0.5.0rc1+ge95a7fc.d20261226.py3` | [flagos-ai/vllm-plugin-FL](https://github.com/flagos-ai/vllm-plugin-FL) |
| FlagTree / Triton | `0.8.0rc1.post20261226+evas3.6` (`triton` `3.6.0`, source tree at `/opt/flagtree`) | [flagos-ai/FlagTree](https://github.com/flagos-ai/FlagTree) |
| FlagGems | `5.5.0rc1.post20261226` | [flagos-ai/FlagGems](https://github.com/flagos-ai/FlagGems) |
| FlagGems-vLLM | `0.3.0rc1.post20261226` | [flagos-ai/FlagGems-vllm](https://github.com/flagos-ai/FlagGems-vllm) |
| PyTorch / torchvision / torchaudio | `2.11.0+cpu` / `0.26.0+cpu` / `2.11.0+cpu` | [pytorch/pytorch](https://github.com/pytorch/pytorch) |
| `torch_lpu` | `2.11.0+tag.cxx11.abi` | [Release Info](https://flagos-ai.github.io/release-info/runtime/evas-e200-0.2.6.65/) |
| `torch_c_dlpack_ext` / `apache-tvm-ffi` | `0.1.4+lpu` / `0.1.16` | [Release Info](https://flagos-ai.github.io/release-info/runtime/evas-e200-0.2.6.65/) |
| `flash-evo` (XCCL + kernels) | `2.6.64` | [Release Info](https://flagos-ai.github.io/release-info/runtime/evas-e200-0.2.6.65/) |
| `epu` (MLIR `fc-opt` / `fc-translate`) | `0.7.0` | [Release Info](https://flagos-ai.github.io/release-info/runtime/evas-e200-0.2.6.65/) |
| NumPy | `1.26.4` | [numpy/numpy](https://github.com/numpy/numpy) |

### Container environment

- Python is `/flagos/bin/python3` (`3.10`, packages in
  `/flagos/lib/python3.10/site-packages`). FlagTree's Triton (`evas` backend) is
  the source tree at `/opt/flagtree`, on `PYTHONPATH=/opt/flagtree`.
- Environment variables (`GEMS_VENDOR=evas`, `USE_FLAGGEMS=1`,
  `ENABLE_DOUBLE_DIE=1`, `VLLM_USE_V2_MODEL_RUNNER=1`, `PYTHONPATH`, SDK
  `LD_LIBRARY_PATH`, etc.) come from `/etc/profile.d/` via `/etc/bash_env.sh`;
  `VLLM_PLUGINS=fl` is set in the image.
- **Start Python via `vllm-serve` or `bash -lc`** (which load `/etc/bash_env.sh`);
  calling `/flagos/bin/python` directly misses `PYTHONPATH`. Do not source host
  environment scripts or set `TORCH_LPU_INSTALL_DIR` inside the container.

## 1. Check the host and cards

Host prerequisites:

- Linux host with EVAS cards and driver loaded (validated: Ubuntu 22.04, driver
  module `2.0.4`, four 48 GiB dual-die cards).
- Docker installed and access to `/dev/ev*` and `/dev/ev_ctrl`.
- Network access to `harbor.baai.ac.cn` to pull the base image (otherwise load
  it from a `docker save` archive produced on a machine that has it).

```bash
cat /sys/module/evas/version   # expected: 2.0.4
ev-smi                         # card inventory, memory and process owners
ls /dev/ev* /dev/ev_ctrl
docker pull "$IMG"
```

If `ev-smi` is absent from the host `PATH` or exits with an error (mismatched
host tool bundle), read all four cards with the base image's `ev-smi` (verified
compatible with driver `2.0.4`):

```bash
docker run --rm --device /dev/ev_ctrl \
  --device /dev/ev0 --device /dev/ev1 --device /dev/ev2 --device /dev/ev3 \
  --entrypoint ev-smi "$IMG"
```

Card selection and sharing rules:

- The validated server has four cards (`0-3`): TP4 uses cards `0-3` and TP1
  uses card `0` (section 3 shows how to select them).
- Run one job at a time on the cards. Confirm `ev-smi` shows no other job on
  them, and leave at least 20 seconds between jobs on the same cards so device
  resources are released.

## 2. Prepare the checkout, models and output directory

On the host, set these variables once:

```bash
export PLUGIN_SRC="$(cd /path/to/vllm-plugin-FL && pwd)"   # this repository at the delivery revision
export PLUGIN_REV="$(git -C "$PLUGIN_SRC" rev-parse HEAD)"
export PLUGIN_VERSION="0.5.0rc1+g$(git -C "$PLUGIN_SRC" rev-parse --short=8 HEAD)"  # only used if UPDATE_NEEDED
export MODEL_ROOT=/path/to/models     # host directory containing the checkpoints
export WORK_DIR=/path/to/evas-runs    # writable host directory for logs and JSON results
export HOST=127.0.0.1              # listen address; set 0.0.0.0 to serve LAN clients on other machines
mkdir -p "$WORK_DIR"

test -f "$PLUGIN_SRC/pyproject.toml"
test -f "$MODEL_ROOT/Qwen3.6-27B/config.json"
```

`MODEL_ROOT` must contain checkpoint directories named `Qwen3.6-27B`,
`Qwen3.6-35B-A3B`, `Qwen3.6-27B-FP8` and `Qwen3.6-35B-A3B-FP8` (mount parent
directories as needed so the names inside `/models` match). Each checkpoint
directory must contain its `config.json`, tokenizer files and all weight
shards.

## 3. Create a container and set up the plugin

Each arm runs in a fresh container named `evas-serve` so eager and graph modes
never share engine or device state. Before each arm, stop and remove the
previous container (`docker rm -f evas-serve`), confirm `ev-smi` is idle and
leave at least 20 seconds for device resources to be released, then start a new
one from `IMG`:

```bash
docker rm -f evas-serve >/dev/null 2>&1 || true

# TP4: expose all four cards of the server.
docker run -d --name evas-serve \
  --network host --ipc host --shm-size 16g \
  --device /dev/ev0 --device /dev/ev1 \
  --device /dev/ev2 --device /dev/ev3 --device /dev/ev_ctrl \
  -e EV_SET_DEVICES=0,1,2,3 \
  -v "$MODEL_ROOT:/models:ro" \
  -v "$PLUGIN_SRC:/plugin-src" \
  -v "$WORK_DIR:/work" \
  --entrypoint sleep "$IMG" infinity
```

The image already includes a `vllm-plugin-fl` build (see the
[Components inside the base image](#components-inside-the-base-image) table). Check
whether its commit already matches the `$PLUGIN_REV` you want to run:

```bash
docker exec -e PLUGIN_REV="$PLUGIN_REV" evas-serve python3 -c '
import os
from vllm_fl.version import __version__, git_version
rev = os.environ["PLUGIN_REV"]
print("image plugin:", __version__, "git_version:", git_version)
print("MATCH" if git_version and rev.startswith(git_version) else "UPDATE_NEEDED")
'
```

- If it prints `MATCH`, the image's built-in plugin is already the target
  revision — **skip the plugin install** and go to section 4. (Repeat this
  check for each newly created container; an install done in an earlier
  container does not carry over to a fresh one.)
- If it prints `UPDATE_NEEDED`, install **only** the plugin from your mounted
  checkout into the container's `/flagos` Python environment:

```bash
docker exec -e SETUPTOOLS_SCM_PRETEND_VERSION="$PLUGIN_VERSION" \
  evas-serve bash -c '
    git config --global --add safe.directory /plugin-src &&
    /flagos/bin/python -m pip install --no-deps --no-build-isolation /plugin-src
'
```

After either path, confirm the plugin and the preinstalled stack:

```bash
docker exec evas-serve python3 -c '
from importlib.metadata import version
import tvm_ffi
from vllm_fl.version import __version__, git_version
print("plugin:", __version__, "git_version:", git_version)
print("vllm:", version("vllm"), "flag_gems:", version("flag_gems"), "flaggems_vllm:", version("flaggems_vllm"))
print("tvm_ffi:", tvm_ffi.__version__, "apache-tvm-ffi:", version("apache-tvm-ffi"), "torch_c_dlpack_ext:", version("torch-c-dlpack-ext"))
'
```

What to check in the output:

- After a `MATCH` check the reported `__version__` is the baseline plugin version from
  that table and `PLUGIN_REV` starts with `git_version`. After an
  `UPDATE_NEEDED` install, `__version__` = `$PLUGIN_VERSION` (e.g.
  `0.5.0rc1+g<sha>`) and `git_version` is the short git hex prefix of `$PLUGIN_REV`
  (7 hex characters in the release image).
  `SETUPTOOLS_SCM_PRETEND_VERSION` is only needed for that checkout install
  because `0.5.0-dev` checkouts may have no reachable release tag (otherwise
  `setuptools_scm` stamps `0.0.0`).
- `vllm`, `flag_gems` and `flaggems_vllm` report the image versions listed in the
  [Components inside the base image](#components-inside-the-base-image) table.
  `torch_c_dlpack_ext` reports `0.1.4+lpu`.
- **`tvm_ffi` check:** `tvm_ffi` (and `version("apache-tvm-ffi")`) should be
  `0.1.7+lpu`, the LPU build required by `flash-evo` chip-mode operators
  (including XCCL collectives) for tensor `StorageImpl` handling, and
  `import xgrammar` should succeed (the preinstalled `xgrammar` loader passes
  `extra_lib_paths` to `libinfo.load_lib_module`, which requires a compatible
  loader). This release image as shipped reports `0.1.16`: an upstream
  `apache-tvm-ffi 0.1.16` layer overwrote the LPU build during image assembly,
  and `tvm_ffi` `0.1.16` breaks `flash-evo` chip-mode operators (invalid LPU
  storage data pointer). Request a corrected base image with `tvm_ffi`
  `0.1.7+lpu` from the image maintainer.

Why the install flags and mounts:

- `--no-deps` and `--no-build-isolation` are mandatory: they keep the image's
  preinstalled runtime untouched and avoid fetching build backends over the network.
- Mounting `$PLUGIN_SRC` read-write at `/plugin-src` lets `setuptools_scm` write
  `vllm_fl/_version.py` in place and reads git metadata directly (pip writes
  only git-ignored build artifacts, not tracked source files). `git config
  --global safe.directory` lets root inside the container read the bind-mounted
  `.git`. Keep the checkout mount writable for `pip install` (a `:ro` mount
  fails when `setuptools_scm` writes `vllm_fl/_version.py`).
- On Docker hosts with SELinux enforcing on bind mounts, append `:z` to the
  volumes.

Device and environment notes:

- `--network host` puts the server directly on the host network namespace, so
  local checks (`curl http://127.0.0.1:$PORT`) and LAN clients can reach it.
- For a TP1 run, replace the four `--device /dev/evN` lines with
  `--device /dev/ev0` and set `-e EV_SET_DEVICES=0`.
- `EV_SET_DEVICES` must be a **comma-separated** list of ascending card indices
  (`0,1,2,3`), never range syntax (`0-3` is not parsed and yields zero devices).
  When set, `lpu:0..3` map in order to the listed indices. An empty string
  `EV_SET_DEVICES=` also yields zero devices; omit it only to expose all cards.

## 4. Start a service

Create the container with the section 3 block (all four cards for TP4,
card `0` for TP1), then start `vllm-serve` detached inside it. `vllm-serve` is the image's
`/usr/local/bin/vllm-serve` wrapper: it sources `/etc/bash_env.sh` and execs
`/flagos/bin/python -m vllm.entrypoints.openai.api_server "$@"`. Pass the
checkpoint with the `--model` flag (not as a positional argument).

All serve logs are written to `$WORK_DIR/<arm>.serve.log` on the host, and gate
JSON reports go to `$WORK_DIR/results/` via `RESULTS_DIR`.

Two flags in the recipes are worth noting:

- **`--host "$HOST"`**: purely a network bind choice, not a platform limit.
  The default `HOST=127.0.0.1` binds loopback only (handy for local test runs on
  a shared host without exposing an unauthenticated endpoint). To test from
  other machines on your LAN, set `export HOST=0.0.0.0` (all interfaces) or a
  specific NIC IP in section 2, with your normal network access controls. Local
  checks against `http://127.0.0.1:$PORT` still work in both cases.
- **`--allowed-local-media-path`**: the acceptance test client
  (`tools/adaptation-gate-cases/case_utils.py`) sends images as `file://` URIs
  pointing at `tools/adaptation-gate-cases/images/`. vLLM rejects local `file://`
  URLs unless their directory is explicitly allow-listed. Point this flag at
  `/plugin-src/tools/adaptation-gate-cases/images`. Text-only clients do not
  need it.

### TP1 Qwen3.6-27B-FP8 (single card, eager)

Run section 3 with `-e EV_SET_DEVICES=0` and `--device /dev/ev0`, then:

```bash
docker exec -d evas-serve bash -c 'exec vllm-serve "$@" > /work/tp1-27b-fp8-eager.serve.log 2>&1' _ \
  --model /models/Qwen3.6-27B-FP8 \
  --served-model-name /models/Qwen3.6-27B-FP8 \
  --host "$HOST" --port 8000 --tensor-parallel-size 1 \
  --max-model-len 8192 --max-num-batched-tokens 512 --max-num-seqs 8 \
  --allowed-local-media-path /plugin-src/tools/adaptation-gate-cases/images \
  --limit-mm-per-prompt '{"image":8,"video":0}' \
  --mm-processor-kwargs '{"max_pixels":1048576}' \
  --trust-remote-code --no-enable-flashinfer-autotune --no-enable-prefix-caching \
  --gpu-memory-utilization 0.80 --enforce-eager
```

For **graph** mode on the same model: remove and recreate the container with
section 3 (clean device state), run the same command **without**
`--enforce-eager` and write to a different log name (e.g. `...-graph.serve.log`).

### TP1 Qwen3.6-35B-A3B-FP8 (single card, eager)

Same as above with `--model /models/Qwen3.6-35B-A3B-FP8` and KV flags
`--gpu-memory-utilization 0.90 --kv-cache-memory-bytes 1073741824` (1 GiB pool).

### TP4 (all four cards, all four variants)

Run section 3 with all four devices and `-e EV_SET_DEVICES=0,1,2,3`. Set `MODEL`
and the matching KV flags from the table below, then run the start command:

```bash
MODEL=/models/Qwen3.6-27B     # also: Qwen3.6-35B-A3B / Qwen3.6-27B-FP8 / Qwen3.6-35B-A3B-FP8

docker exec -d evas-serve bash -c 'exec vllm-serve "$@" > /work/tp4.serve.log 2>&1' _ \
  --model "$MODEL" --served-model-name "$MODEL" \
  --host "$HOST" --port 8000 --tensor-parallel-size 4 \
  --disable-custom-all-reduce \
  --max-model-len 8192 --max-num-batched-tokens 512 --max-num-seqs 8 \
  --allowed-local-media-path /plugin-src/tools/adaptation-gate-cases/images \
  --limit-mm-per-prompt '{"image":8,"video":0}' \
  --mm-processor-kwargs '{"max_pixels":1048576}' \
  --trust-remote-code --no-enable-flashinfer-autotune --no-enable-prefix-caching \
  --gpu-memory-utilization 0.80
```

Replace the last line with the model's row from this table, and add
`--enforce-eager` at the end for eager mode (omit for graph mode). Give each arm
its own log filename in `> /work/<arm>.serve.log` so runs are never overwritten:

| Model | KV-pool flags (last line) |
|---|---|
| `Qwen3.6-27B` (bf16) | `--gpu-memory-utilization 0.80` (profiled pool) |
| `Qwen3.6-35B-A3B` (bf16) | `--gpu-memory-utilization 0.90 --kv-cache-memory-bytes 4831838208` (4.5 GiB) |
| `Qwen3.6-27B-FP8` | `--gpu-memory-utilization 0.80 --kv-cache-memory-bytes 4831838208` (4.5 GiB) |
| `Qwen3.6-35B-A3B-FP8` | `--gpu-memory-utilization 0.90 --kv-cache-memory-bytes 4831838208` (4.5 GiB) |

Before switching arms on the same cards, use the fresh-container and 20 s pause
procedure from the start of section 3 (`docker rm -f` reaps the engine and all
worker processes).

### Deltas against the shipped baseline configs

[`tests/models/qwen3_6`](../../tests/models/qwen3_6) ships reference YAMLs for
these checkpoints (the TP4 YAMLs are the closest match to the section 4 recipes above).
Where the LPU recipes differ from those reference values:

| Field | Baseline (YAML or default) | LPU recipe |
|---|---|---|
| `trust_remote_code` | `false` | `--trust-remote-code` (same as `tools/adaptation-gate-cases/run_serve_*.sh`) |
| `max_num_batched_tokens` | unset | `512` |
| `max_num_seqs` | unset | `8` |
| `gpu_memory_utilization` | `0.95` | `0.80` (27B) or `0.90` (35B) |
| KV pool override | unset | TP1 35B-FP8: 1 GiB `--kv-cache-memory-bytes`; TP4 27B-FP8 and TP4 35B (bf16/FP8): 4.5 GiB `--kv-cache-memory-bytes` |
| `enable_prefix_caching` | unset (default on) | off (`--no-enable-prefix-caching`) |
| `enable_flashinfer_autotune` | unset (default on) | off (`--no-enable-flashinfer-autotune`) |
| multimodal limits | unset | `--limit-mm-per-prompt '{"image":8,"video":0}'` and `--mm-processor-kwargs '{"max_pixels":1048576}'` |

`--disable-custom-all-reduce` is also passed on TP4 (same as baseline TP4 YAMLs) and omitted at TP1.

Reasons for the LPU-specific values:

- `--max-model-len` is set explicitly to the baseline `8192` rather than left at
  the checkpoint's native context window, which would reserve KV beyond card
  memory at init.
- `max_num_batched_tokens` is also the init-time profiling dummy forward size;
  512 keeps activation peaks low and still covers `max_num_seqs` chunked
  prefill.
- Prefix caching is off in the validated recipes because reuse across the
  GDN recurrent state has not been validated.
- FlashInfer autotune is CUDA-only; disabling it avoids a CUDA warmup pass on LPU.
- On 48 GiB cards the profiler estimate can leave a sub-block shortfall;
  pinning the KV pool (1 GiB for TP1 35B-FP8, 4.5 GiB on TP4) avoids startup
  shortfalls while holding far more than `8192` tokens.

### Parallel collectives (TP)

- When FlagCX is disabled (`FLAGCX_PATH` unset, `PyFlagcxCommunicator` disabled),
  `patches/flashevo_ccl.py` routes `CommunicatorFL` `all_reduce`,
  `reduce_scatter`/`reduce_scatterv` and `all_gather`/`all_gatherv` on the global
  LPU group through flashevo XCCL. `--disable-custom-all-reduce` disables vLLM's
  custom all-reduce, not this XCCL path.
- Non-activation tensors (such as 1D integers) use `torch.distributed` directly.
  Activation tensors use XCCL only after all ranks agree over a gloo CPU group
  that XCCL is available; only when every rank's precheck declines does the group
  fall back to `torch.distributed` (refused on row-split tensors).
- Once XCCL init starts, a failure cleans up, latches a failure flag and raises,
  so the job aborts instead of mixing XCCL and `torch.distributed` across ranks.
  Successful init logs `flashevo XCCL dist initialized (rank=..., world_size=4)`.

## 5. Verify inference

With the TP4 defaults above (`PORT=8000`, log `/work/tp4.serve.log`, served model
`/models/Qwen3.6-27B` — adjust for your run):

```bash
# Run on the host; serve log is in $WORK_DIR:
docker exec evas-serve bash -lc 'grep -E "Using V2 Model Runner|flashevo XCCL dist initialized|Application startup complete" /work/tp4.serve.log | tail -5'

curl --fail --silent --show-error http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"/models/Qwen3.6-27B","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

`Using V2 Model Runner` and `Application startup complete` appear in the log and
the response returns a non-stream completion for the requested model.

## Verification and acceptance

### Install pytest for running tests

The image does not include `pytest`. Install it into a container from section 3
before running unit or gate tests (you can keep serving in other containers;
`pytest` and its two small test-only dependencies do not touch model runtime
packages). If you recreate containers for test runs, install it in each new
test container.

With PyPI access (pass proxy settings with `docker exec -e ...` if your host
needs them):

```bash
docker exec evas-serve /flagos/bin/python -m pip install "pytest>=8,<10"
```

Offline: download the three pure-Python wheels for your Python version on a
machine with internet access — `pytest` (8.x or 9.x), `pluggy` and `iniconfig`
(`packaging` is already in the image) — put them in a host directory
`/path/to/wheels`, and mount it into the test container by adding
`-v /path/to/wheels:/wheels:ro` to the section 3 `docker run` command. Then run:

```bash
docker exec evas-serve /flagos/bin/python -m pip install --no-index --find-links=/wheels "pytest>=8,<10"
```

### Unit tests

Run inside the container from a clean copy of the source tree. The copy keeps
`vllm_fl/` alongside `tests/` (needed by modules that read source files during
collection) and excludes `__pycache__`/`*.pyc` (stale host bytecode caches embed
host paths that break `inspect.getsource` inside the container):

```bash
docker exec evas-serve bash -lc '
  rm -rf /tmp/unit-src && mkdir -p /tmp/unit-src &&
  tar -C /plugin-src --exclude=.git --exclude=__pycache__ --exclude="*.pyc" -cf - \
    pyproject.toml vllm_fl tests tools | tar -xf - -C /tmp/unit-src &&
  cd /tmp/unit-src &&
  FL_TEST_PLATFORM=evas python3 -m pytest tests/unit_tests -k "test_evas" \
    --ignore=tests/unit_tests/coverage -p no:cacheprovider
'
```

### Serving adaptation gate (5 scenarios, 26 requests per mode)

Gate files live in [`tools/adaptation-gate-cases/`](../../tools/adaptation-gate-cases/README.md).
Each mode runs `test_text.py` (single + 8 concurrent text), `test_image.py`
(single exact OCR of `hello vllm` + 8 concurrent image), and
`test_mix_text_image.py` (4 text + 4 image concurrent). JSON reports are written
under `$WORK_DIR/results/` on the host.

Start a section 4 recipe for the model and mode (eager keeps `--enforce-eager`,
graph omits it), following the section 3 fresh-container procedure between
arms. With `PORT=8000`, once `http://127.0.0.1:$PORT/v1/models` answers, run the
existing test files from inside the container:

```bash
PORT=8000
MODEL=/models/Qwen3.6-27B
docker exec evas-serve bash -lc "
  cd /plugin-src/tools/adaptation-gate-cases &&
  PYTHONDONTWRITEBYTECODE=1 RESULTS_DIR=/work/results REQUEST_TIMEOUT=1800 \
    PORT=$PORT MODEL_PATH=$MODEL \
    python3 -m pytest -sv -p no:cacheprovider \
    test_text.py test_image.py test_mix_text_image.py
"
```

`REQUEST_TIMEOUT=1800` (seconds) sets the per-request HTTP client timeout (the gate default is 300s); use it so long eager generations (up to 512 output tokens) are not cut off before finishing.

For the single exact OCR case only (for example TP4 FP8 OCR recheck):

```bash
PORT=8000
MODEL=/models/Qwen3.6-35B-A3B-FP8
docker exec evas-serve bash -lc "
  cd /plugin-src/tools/adaptation-gate-cases &&
  PYTHONDONTWRITEBYTECODE=1 RESULTS_DIR=/work/results REQUEST_TIMEOUT=1800 \
    PORT=$PORT MODEL_PATH=$MODEL \
    python3 -m pytest -sv -p no:cacheprovider \
    test_image.py::test_image_single
"
```

Each run writes `RESULTS_DIR/<label>/port-<port>/<scenario>.json` with request
inputs, outputs, per-response checks and `summary.passed_count` /
`summary.request_count`. `MODEL_PATH` must match `--served-model-name` (as in
the recipes), or set `SERVED_MODEL_NAME` explicitly to your served model name
(the test client checks `SERVED_MODEL_NAME` first and falls back to `MODEL_PATH`).

Official model matrix in `tools/adaptation-gate-cases/README.md`: two models
`Qwen3.6-27B` and `Qwen3.6-35B-A3B`, each in eager and graph modes, five
scenarios per mode. On LPU run this matrix at TP4 (`--tensor-parallel-size 4`) and
`--max-model-len 8192` with the section 4 recipes.

## Compatibility boundaries

| Scope item | Boundary |
|---|---|
| Model runner | V2 model runner (`VLLM_USE_V2_MODEL_RUNNER=1`, set by the image); confirm `Using V2 Model Runner` in the serve log. V1-only paths (including `VLLM_USE_V2_MODEL_RUNNER=0` and parallel drafting combinations outside V2 support) are out of scope. |
| Graph capture | TP1 or TP4 with `PP=DP=1` runs segmented LPUGraph with `FULL_DECODE_ONLY` capture (up to 8 capture buckets); other topologies run eager. `--enforce-eager` forces eager mode. |
| Async scheduling | Disabled on LPU by the platform; `--no-async-scheduling` is honored. |
| KV cache block size | 128 (set by the platform); do not override. FP8 KV cache is not supported. |
| Attention | GQA uses `EvasAttentionBackend` (`AttentionBackendEnum.CUSTOM`). Supported attention types: `DECODER`, `ENCODER`, `ENCODER_ONLY`. `ENCODER_DECODER`, MLA, ALiBi and attention sinks are not supported. |
| Prefix caching | Disabled in the validated recipes (GDN recurrent state reuse is not validated). |
| Speculative decoding | Not supported on GDN layers. |
| FP8 | `Qwen3.6-27B-FP8` and `Qwen3.6-35B-A3B-FP8` use per-block E4M3 weights with 128x128 activation quantization blocks and the EVAS W8A8 linear kernel; other block shapes are rejected explicitly. |
| Vision | Keep `max_pixels` at `1048576` as in the section 4 recipes; the ViT path uses Evas flash attention with a chunked fallback. |
| Card sharing | Run one job at a time on cards `0-3` (TP4) or card `0` (TP1); do not share cards between concurrent jobs. |

## Recorded acceptance

All rows below were measured at TP4 (`--tensor-parallel-size 4`, `EV_SET_DEVICES=0,1,2,3`,
`ENABLE_DOUBLE_DIE=1`) with the section 4 serve recipes on `Qwen3.6-27B`, `Qwen3.6-35B-A3B`
and their FP8 variants, using the release base image from [Deployment stack](#deployment-stack) with this
plugin package installed (non-editable install into `site-packages`, section 3). Each run executed
the official adaptation gate ([Serving adaptation gate](#serving-adaptation-gate-5-scenarios-26-requests-per-mode):
5 scenarios, 26 requests per mode, `max_model_len=8192`, `REQUEST_TIMEOUT=1800`).

Environment note: as shipped, the release image reports `tvm_ffi` `0.1.16` (section 3), so
the containers used for these runs had the LPU `tvm_ffi` `0.1.7+lpu` package files and an
`extra_lib_paths` compatibility update to `libinfo.load_lib_module` restored inside the
container writable layer only (base image unchanged); we verified that `tvm_ffi` reported
`0.1.7+lpu` and that `import xgrammar` succeeded in those containers.

Every run completed in a clean, uncontended window with no competing jobs on the cards and a
single continuous server process (no restarts).

| Model | Mode | Result |
|---|---|---|
| `Qwen3.6-27B` | eager | 5/5 scenarios passed |
| `Qwen3.6-27B` | graph | 5/5 scenarios passed |
| `Qwen3.6-35B-A3B` | eager | 5/5 scenarios passed |
| `Qwen3.6-35B-A3B` | graph | 5/5 scenarios passed |
| `Qwen3.6-27B-FP8` | eager | 5/5 scenarios passed; standalone OCR 1/1 |
| `Qwen3.6-27B-FP8` | graph | 5/5 scenarios passed; standalone OCR 1/1 |
| `Qwen3.6-35B-A3B-FP8` | eager | 5/5 scenarios passed; standalone OCR 1/1 |
| `Qwen3.6-35B-A3B-FP8` | graph | 5/5 scenarios passed; standalone OCR 1/1 |

Notes on the rows above:

- For FP8 rows, standalone OCR reran `test_image.py::test_image_single` once more on the same server (`REQUEST_TIMEOUT=1800`); the JSON summary reported `passed` (1/1 request) and the returned text contained `HELLO` and `VLLM`.
- Supplementary unit checks (outside this adaptation gate): in the same image, `FL_TEST_PLATFORM=evas python3 -m pytest tests/unit_tests -k "test_evas" --ignore=tests/unit_tests/coverage` gave `380 passed, 30 skipped`, and the canonical flashevo smoke and a same-PGID `mp.spawn` XCCL probe passed.

## Troubleshooting

- **Import fails or `triton` resolves without the `evas` backend:** start Python
  via `vllm-serve` or `bash -lc` (or `source /etc/bash_env.sh`) so
  `PYTHONPATH=/opt/flagtree` and the `/etc/profile.d` settings are loaded.
- **Edits in `$PLUGIN_SRC` do not change the running container's behavior:**
  section 3 installs a non-editable copy into the container's `site-packages`.
  After editing files in the host checkout, re-run the install with
  `--force-reinstall` (added to the section 3 `UPDATE_NEEDED` command;
  `SETUPTOOLS_SCM_PRETEND_VERSION` is still required) and restart `vllm-serve`:

  ```bash
  docker exec -e SETUPTOOLS_SCM_PRETEND_VERSION="$PLUGIN_VERSION" \
    evas-serve bash -c '
      git config --global --add safe.directory /plugin-src &&
      /flagos/bin/python -m pip install --force-reinstall --no-deps --no-build-isolation /plugin-src
  '
  ```

  (`--force-reinstall` is needed because `pip` skips an already-installed
  version string; `--no-deps` keeps image libraries intact.) Recreating the
  container from `IMG` and running section 3 again also works.
- **Startup KV budget error after changing model flags:** use the
  `--gpu-memory-utilization` and KV pool flags from the section 4 table for that
  exact model and TP size, together with `--max-model-len 8192`.
- **`ev-smi` shows cards held when you have no job running:** another job on the
  shared host may be using them; check `ev-smi` process owners and wait for
  them to release the cards. If cards stay occupied with no owning process
  after an abnormal exit, capture `ev-smi` and the serve log and escalate to
  the cluster administrator for recovery rather than running device resets.
- **Flashevo XCCL init fails at startup:** by design, an XCCL init failure
  aborts startup instead of falling back mid-run. Confirm cards `0-3` are idle
  in `ev-smi` with no other job running, then restart the arm in a fresh
  container. If XCCL init still fails on idle cards, keep the serve log and
  escalate.
