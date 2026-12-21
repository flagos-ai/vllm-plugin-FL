# EVAS LPU Deployment Guide

The Evas backend serves EVAS E100 LPUs through the vendor `torch_lpu`
extension, FlagTree's Triton compiler and FlagGems. vLLM is installed as an
empty distribution and the plugin supplies the LPU platform, the attention
backend and the dispatch overrides; no CUDA package is involved anywhere in the
process.

The validation targets are `Qwen3.6-27B`/`-FP8` and `Qwen3.6-35B-A3B`/`-FP8`.
The checkpoints are hybrid stacks that interleave GatedDeltaNet linear-attention
layers with full-attention layers, so one run exercises the GDN path as well as
GQA.

## Validated software stack

`Provisioning` says where a component comes from: `image` components are used
as-is from the runtime image; `source` components are installed on top of it;
`host` components are not pip packages -- the card hardware, the kernel module,
and the SDK directory used by the bare-metal path. The container receives only
device nodes through `--device`, not the host SDK directory. The supported
container path installs the `source` rows over the image; FlagTree and
FlagGems are replaced together because the image builds are not pairable with
the source FlagGems-vLLM (see the pairing caveat below). Bare metal installs
the runtime wheels and all five `source` components itself.

| Component | Requirement | Provisioning |
|---|---|---|
| Prebuilt image | `harbor.baai.ac.cn/flagos-runtime/flagos-runtime-evas-e200-0.2.6.65:2.3.0` (x86_64, Ubuntu 24.04; base image `harbor.baai.ac.cn/flagos-base/flagos-base-evas-e200-0.2.6.65:2.3.0`) | image to pull |
| Accelerator | EVAS E100 LPU | host (hardware) |
| Evas kernel module | `2.0.4`, read with `cat /sys/module/evas/version` | host |
| Evas SDK | `epoch-evas_e200_sdk_ubuntu2204_x86_0.2.6.65_sp8_release` | host (SDK directory for bare-metal path; image path uses its built-in equivalent device stack) |
| Python | 3.10; the `torch_lpu` wheels are cp310-only | image |
| PyTorch | `2.11.0+cpu` | image |
| torchvision | `0.26.0+cpu` | image |
| torchaudio | `2.11.0+cpu` | image |
| torchcodec | `0.16.0+cpu` | source (optional; text-only serving does not need it, video decoding does) |
| torch_lpu | `2.11.0+tag.cxx11.abi` | image |
| torch_c_dlpack_ext | `0.1.4+lpu` | image |
| apache-tvm-ffi | `0.1.7+lpu` | image |
| NumPy | `1.26.4` (pinned by the `torch_lpu` stack) | image |
| epu | `0.7.0`; supplies the `fc-translate` tool used by FlagTree's EmitC path | image |
| Collective library | `flash-evo` `2.6.64`; the process-group backend is named `zccl` | image |
| vLLM | `0.32.0` empty distribution | source (`pip install --no-deps --ignore-requires-python`) |
| FlagTree | `0.8.0+evas3.6`, supplying the in-process Triton compiler | source (build on the target host before replacing the image build) |
| Triton | `3.6.0`, the in-process compiler shipped by FlagTree | with FlagTree (source) |
| FlagGems | `5.4.0` (source builds report a date+commit string) | source (the image build lacks a symbol FlagGems-vLLM imports) |
| FlagGems-vLLM | `0.3.0.dev1` | source |
| vllm-plugin-FL | the delivery revision of this repository | source |

The Evas SDK directory number and the loaded kernel module version are not the
same thing: the directory above ships module `2.0.4`. Read the module version
from `/sys/module/evas/version` instead of inferring it from the SDK path.
SDK acquisition and the prebuilt image are owned outside this repository
(platform owner).

The runtime image is labeled E200 but serves the E100 cards this guide targets:
both products run the same EVAS software stack (`torch_lpu`, Evas SDK, kernel
module 2.0.4), and the model name only records which product the platform
release was certified on. Verify with `ev-smi` inside the container before
serving.

There are two deployment paths: the published runtime image (container path;
users of the image skip the host bootstrap below) and bare metal (the conda or
venv steps below).

The image release page (flagos-ai.github.io/release-info/zh-cn/runtime/
evas-e200-0.2.6.65/) documents version 2.3.0 (2026-12-11/12) and host driver
`2.0.4`. It ships PyTorch `2.11.0+cpu`, `torch_lpu 2.11.0+tag.cxx11.abi`,
`torch_c_dlpack_ext 0.1.4+lpu`, `apache-tvm-ffi 0.1.7+lpu`, `epu 0.7.0`,
`flash-evo 2.6.64`, and FlagTree `0.8.0+evas3.6` under `/opt/flagtree` (its
in-process Triton reports `3.6.0`).

The image is not a turnkey vLLM image. An inventory of `...:2.3.0` found no
`vllm`, no FlagGems-vLLM, no `torchcodec`, and none of vLLM's Python
dependencies (`transformers`, `pydantic`, `fastapi`, `tokenizers`, ...). Its
bundled FlagGems is `5.6.0.dev20261211`, which does not export the
`is_stream_capturing` symbol this repository's FlagGems-vLLM imports.
Installing only the plugin therefore does not start a service: section 3
installs vLLM with its dependencies and the source components inside the
image. `torchcodec` is optional -- text-only serving does not need it, video
decoding does. When the release page ships a vLLM/FlagGems-vLLM pair matching
this repository, revisit this paragraph.

Pairing caveat: mixing the image's release FlagTree with source FlagGems
reaches JIT and then fails in the image compiler (`arith.select` with an `i8`
condition). Use one release line throughout, or build FlagTree from source on
the target host before replacing the image's FlagGems. The validated TP1
verification used the full source three-piece set.

Start the container with only the cards the host exposes (this host has
`/dev/ev0` and `/dev/ev_ctrl`) and mount the checkouts and output directories
read-write. Containers run as root by default and leave root-owned files on the
host mounts; pass `--user "$(id -u):$(id -g)"` so the host user can edit the
outputs:

```bash
docker run --rm -it \
  --device /dev/ev0 --device /dev/ev_ctrl \
  --user "$(id -u):$(id -g)" \
  -v /path/to/project_fl:/work \
  harbor.baai.ac.cn/flagos-runtime/flagos-runtime-evas-e200-0.2.6.65:2.3.0 bash
```

`ev-smi` inside the container reports the same card as the host (verified on
this image: card 0, driver 2.0.4), which confirms the device mounts.

If worker processes report that shared memory is exhausted, add `--shm-size
16g` (or `--ipc=host`); the recorded runs used Docker's default `/dev/shm`.

The PyTorch build must carry the `+cpu` label; CUDA-labelled builds (for
example `+cu130`) are outside the supported scope for the V2 model runner on
LPU.

## Execution scope

- **Graphs.** `evas` is in the `PlatformFL.support_static_graph_mode` vendor
  list, so the O2 default resolves to segmented LPUGraph `FULL_DECODE_ONLY`
  capture. The graph mode and capture sizes come from the compilation config;
  the platform narrows them to what the gate has validated: capture happens at
  TP1 or TP4 with pipeline and data parallelism both set to 1. Buckets are
  bounded by 8 because the shared TaskMem descriptor pool is finite. It picks
  two buckets for dense and compact MoE models and a single bucket for deep
  MoE models. Other parallel topologies run eager automatically. `--enforce-eager` forces eager-only behaviour and is what the
  recorded eager gate arms use; graph arms drop it.
- **Async scheduling is disabled** by the platform for `device_type == "lpu"`
  (the step overlap races the small-pool allocator and the static graph input
  buffers); an explicit `--no-async-scheduling` is already honoured.
- **KV cache block size is forced to 128** for `device_type == "lpu"` in
  [`vllm_fl/platform.py`](../../vllm_fl/platform.py); do not try to override it.
- **Attention.** GQA models bind `EvasAttentionBackend` under
  `AttentionBackendEnum.CUSTOM`. The MLA entry point in
  [`evas.py`](../../vllm_fl/dispatch/backends/vendor/evas/evas.py) resolves to
  `impl/attention/mla_attention.EvasMLABackend`, a module this branch does not
  carry, so MLA models are outside this branch's scope.
- **GatedDeltaNet.** [`vllm_fl/ops/fla/chunk.py`](../../vllm_fl/ops/fla/chunk.py)
  selects `flag_gems.fused.FLA` whenever `chunk_gated_delta_rule_fwd` is
  eligible for FlagGems. That module does not exist in this stack, so on LPU the
  op must stay off the FlagGems list and the upstream
  `vllm.third_party.flash_linear_attention` implementation is used instead. See
  [Configure the runtime](#4-configure-the-runtime) for the exact setting. The
  fallback is verified on the 0.5 stack: the recorded TP1 and TP4 runs log
  `Using Triton/FLA GDN prefill kernel` and pass.
- **FP8 checkpoints.** `Qwen3.6-27B-FP8` carries its quantization in the
  checkpoint (per-block E4M3 weights with `weight_scale_inv` scales); no extra
  FP8 environment variable is required to serve it. Activation quantization is
  internal to the backend, and layer shapes the Triton kernel declines fall
  back to a dequantized W8A8 reference, so no native GEMM path is claimed.
- **One process group per card set.** A card set belongs to a single job; two
  jobs sharing cards are outside the supported scope. The 20 s idle check is
  part of [Check the host](#1-check-the-host).
- **Memory.** A die holds 24 GiB. `ENABLE_DOUBLE_DIE=1` exposes both dies as one
  device, which is the configuration the recorded runs use.

### Model runner boundary (V2)

The 0.5 line runs vLLM's **V2 model runner**. The kernel replacements this
backend installs (block table, input batch, sampler, logit bias, logprob,
grammar bitmask) and its segmented LPUGraph manager all bind V2 seams; the V1
`ModelRunnerFL` path is not adapted and is not a fallback.

Configurations that would need `VLLM_USE_V2_MODEL_RUNNER=0` -- that is, the
features vLLM 0.32 itself routes to V1 because V2 does not implement them --
are outside this backend's scope:

| Configuration selecting V1 | Status on EVAS |
|---|---|
| `external_launcher` backend with pipeline parallelism > 1 | Not adapted |
| Speculative methods `suffix`, `medusa`, `mlp_speculator`, `custom_class` | Not adapted |
| EAGLE parallel drafting (`parallel_drafting` outside `dflash`/`dspark`) | Not adapted |
| Heterogeneous-vocabulary draft models | Not adapted |
| `ubatching` / DBO features listed by vLLM as V2-unsupported | Not adapted |
| Explicit `VLLM_USE_V2_MODEL_RUNNER=0` | Not adapted |

This boundary is the same one the recorded gates ran under: every serve log of
the 0.5 matrix reports `Using V2 Model Runner`, and the engine builds
the upstream `vllm.v1.worker.gpu.model_runner.GPUModelRunner` with EVAS patches.
To confirm the actual runner for a deployment, read that line in the serve log
or check `use_v2_model_runner=True` on the resolved config. Seeing the V1
runner means the configuration has
left the supported set, not that a fallback exists. The 0.3 line has a separate
backend and is not described by this section.

## 1. Check the host

Confirm the loaded driver, the card inventory, and an idle card group. On bare
metal the commands use `EVAS_SDK_ROOT` (set up in
[Prepare the host](#3-prepare-the-host)); in the container `ev-smi` is on the
image's `PATH`.

```bash
cat /sys/module/evas/version   # loaded kernel module, e.g. 2.0.4
"$EVAS_SDK_ROOT/tools/ev-smi"  # bare metal: card inventory and process ownership
ev-smi                         # container: same information, from the image PATH
```

`ev-smi` is the Evas counterpart of `nvidia-smi`: it lists every card and the
process holding it. Cross-check with `ps` and pick a group with no foreign
owner. Use a contiguous 4-card group for TP4 and a single card for TP1; select
the group with `EV_SET_DEVICES` (see
[Configure the runtime](#4-configure-the-runtime)) and leave at least 20 s
between runs so the previous job has released the device.

## 2. Prepare the model

Keep one directory per checkpoint and address it by an absolute path; the
recorded runs use `/models/<checkpoint>`.

```bash
test -f /models/Qwen3.6-27B-FP8/config.json && echo ready
```

On a machine without them, fetch the weights with ModelScope into the same
layout and keep them outside the container so they survive image recreation.

## 3. Prepare the host

The two deployment paths share the source installs below but provide the
device stack differently. Follow the subsection for your path first, then the
shared installs.

### Bare metal

Source the SDK, then point the interpreter at the vendor extension. The SDK's
`set_env_hgss.sh` supplies the driver and compiler search paths; the remaining
lines cover the pieces it does not set.

```bash
export EVAS_SDK_ROOT=/path/to/epoch-evas_e200_sdk_ubuntu2204_x86_0.2.6.65_sp8_release
source "$EVAS_SDK_ROOT/config/set_env_hgss.sh"

export TORCH_LPU_INSTALL_DIR="$CONDA_PREFIX/lib/python3.10/site-packages/torch_lpu"
export LD_LIBRARY_PATH="$TORCH_LPU_INSTALL_DIR/lib:$LD_LIBRARY_PATH"
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=0x40000
```

### Container

The runtime image carries the device stack (Python, PyTorch, `torch_lpu`,
`torch_c_dlpack_ext`, `apache-tvm-ffi`, `epu`, FlagTree, FlagGems, flash-evo)
and the SDK's equivalent runtime. The container receives only device nodes
through `--device`, not the host SDK directory: do not source
`set_env_hgss.sh` or set `CONDA_PREFIX` / `TORCH_LPU_INSTALL_DIR` inside it.
Run the shared source installs below inside the container; see the stack
section above for why the image builds cannot be used as-is.

### Source installs (both paths)

Five components are installed from source on both paths, in dependency order
from the runtime stack upward: FlagTree, FlagGems, FlagGems-vLLM, vLLM, then
vllm-plugin-FL. The image rows in the validated stack table are the release
builds these replace; see the pairing caveat above before mixing them with the
image's compiler. Keep the source trees from one delivery round together;
mixing revisions across them is outside the validated configuration. When
reinstalling over the image, use `--force-reinstall --no-deps` (the image versions
sort higher, so a plain `pip install -e` reports "already satisfied"), and add
vLLM's Python dependencies explicitly.

| Step | Component | Source install | Detail |
|---|---|---|---|
| 1 | FlagTree | Editable install from a fresh on-target build; `FLAGTREE_BACKEND=evas`, `--no-build-isolation`, `ninja` on `PATH` | Step 1 below |
| 2 | FlagGems | Editable install (`python -m pip install -e .`) from the validated source tree | Step 2 below |
| 3 | FlagGems-vLLM | Editable install (`python -m pip install -e .`) from the paired source tree | Step 3 below |
| 4 | vLLM | Build v0.32.0 as an `empty` target; install with `--no-deps --ignore-requires-python` | Step 4 below |
| 5 | vllm-plugin-FL | Editable install from the checkout with `--no-deps --no-build-isolation` | Step 5 below |

`GLIBC_TUNABLES` raises the static-TLS reservation. It is required on every
deployment path, the container included: with the variable absent,
`torch_lpu` fails at import with `cannot allocate memory in static TLS block`
(`libzop.so.0`), before any model code runs. The runtime image already sets
this value in its image configuration, so a plain `docker run` inherits it;
keep it when overriding the environment (`docker run -e ...` or a shell that
does not preserve the image configuration) and do not clear it for ad-hoc
probes.

**Step 1 -- FlagTree.** It supplies the `triton` package carrying the Evas
backend, so install it before FlagGems. Install from
https://github.com/flagos-ai/FlagTree

It must be built on the target host (on the container path, build inside the
container so the install lands in the Python that serves): its build tree
embeds absolute paths and cannot be copied from another machine. Check out the
revision listed in the
validated stack table; on a machine without network access, transfer the
checkout as an archive (`git archive`) from a machine that has it so the
revision stays exact. `/tmp/ftsrc` is a fresh copy of that checkout with
`build/` and `.git/` excluded. Keep ninja on `PATH`, a known-good LLVM/MLIR
cache at `~/.triton/llvm` (`/root/.triton/llvm` when running as root; copied
in, no network), and install
`zlib1g-dev` / `libxml2-dev` for the `ZLIB::ZLIB` and LibXml2 build targets.
Set `FLAGTREE_BACKEND=evas`: the default build
(`TRITON_CODEGEN_BACKENDS=nvidia;amd`) omits the Evas dialect and the engine
later fails with `AttributeError: module 'triton._C.libtriton' has no
attribute 'evas'`. After copying the tree, repoint the absolute symlinks at
the local copy: `python/triton/backends/evas` and
`python/triton/language/extra/evas` -> `/tmp/ftsrc/third_party/evas/...`.

```bash
export FLAGTREE_BACKEND=evas
export MAX_JOBS=32
cd /tmp/ftsrc
python -m pip install -v --no-build-isolation -e .
```

Confirm the dialect is exposed before starting a service:

```bash
python -c "import triton._C.libtriton as l; print(hasattr(l, 'evas'))"  # True
```

**Step 2 -- FlagGems.** Install from
https://github.com/flagos-ai/FlagGems

```bash
cd /path/to/flaggems
# Archive checkouts carry no .git, so setuptools_scm cannot derive a version.
# Pin the date+commit string recorded for the delivery round:
SETUPTOOLS_SCM_PRETEND_VERSION=20261210+g01e6eaa9f \
  python -m pip install -e .
```

The value above is the one the validated stack reports; substitute the string
that `flag_gems.__version__` prints for your delivery round.

**Step 3 -- FlagGems-vLLM.** Install from
https://github.com/flagos-ai/FlagGems-vllm

```bash
cd /path/to/flaggems-vllm
python -m pip install -e .
```

Keep FlagGems and FlagGems-vLLM at the revisions listed above; a stock Triton
wheel does not carry the Evas backend these are paired against.

**Step 4 -- vLLM.** Build v0.32.0 from source as an `empty` target and install
without dependency resolution:

```bash
git clone -b v0.32.0 --depth 1 https://github.com/vllm-project/vllm.git vllm-src
cd vllm-src
VLLM_TARGET_DEVICE=empty python -m pip install -v --no-build-isolation \
  --no-deps --ignore-requires-python .
```

The `empty` target compiles no CUDA kernels: the installed `vllm` tree carries
no `.so` files and no `libcudart`/`libcuda` references, which is the artifact
this stack is validated against. The published manylinux wheel instead ships
CUDA extension objects; nothing on LPU loads them, but they leave dead CUDA
references in the environment. The install flags are required: vLLM 0.32.0
declares `python >= 3.11` and `torch == 2.13.0`, while the LPU stack is 3.10
with torch 2.11; letting pip resolve either requirement substitutes a torch
build that `torch_lpu` does not support. `pip check` reports these mismatches
by design, so it is not a useful gate here. `--no-build-isolation` expects
`setuptools`, `setuptools-rust`, `setuptools-scm`, `cmake` and `ninja` on
`PATH`.

`--no-deps` also leaves vLLM's Python dependencies uninstalled; a bare install
fails at import with `No module named 'regex'`. Install them explicitly from
the same index: the validated container run replayed an 87-package set and
added `click`, `jmespath` and the transitive packages reported by `pip check`.

**Step 5 -- vllm-plugin-FL.** Install from
https://github.com/flagos-ai/vllm-plugin-FL

Editable install from the checkout:

```bash
cd /path/to/vllm-plugin-FL
SETUPTOOLS_SCM_PRETEND_VERSION=0.5.0.dev0 python -m pip install \
  --no-deps --no-build-isolation -e .
```

`torch_lpu`, `torch_c_dlpack_ext`, `apache-tvm-ffi` and `epu` are vendor wheels
that are not published on public PyPI; fetch them from a wheel directory
supplied with the SDK or an operator-provided index. The environment itself is
Python 3.10: create a fresh environment on a new machine and install the
wheels into it. `conda clone` is unreliable on these images; copying an
existing known-good environment directory and rewriting the script shebangs is
what a machine without a fresh build has used. The wheel sources and the
target-host FlagTree build apply to both deployment paths: an image build
consumes the same wheels.

### Verify the installed stack

Read the whole stack back against the table above before configuring a
service:

```bash
cat /sys/module/evas/version
python -c "import torch, torch_lpu; a=torch.rand((2,3), device='lpu'); \
           print((a+a).device)"
python -c "import vllm, flag_gems, flaggems_vllm; \
           print(vllm.__version__, flag_gems.__version__, flaggems_vllm.__version__)"
```

The device probe must print `lpu:0` and `vllm` must report `0.32.0`.
`flaggems_vllm 0.3.0.dev1` is source-installed and absent from the image, so
a missing module is a real installation error. `flag_gems` reports `5.4.0`
for the upstream release but a date+commit string (for example
`20261210+g01e6eaa9f`) for a source build; accept only the
revision recorded for the delivery round, not any `5.4.0`-prefixed wheel.
Any unexpected value means a different wheel or checkout is on `PYTHONPATH`.

## 4. Configure the runtime

| Variable | Value | Effect |
|---|---|---|
| `VLLM_PLUGINS` | `fl` | Activates the plugin. |
| `GEMS_VENDOR` | `evas` | Selects the FlagGems vendor tree. |
| `USE_FLAGGEMS` | `1` | Framework default; LPU needs it on. |
| `ENABLE_DOUBLE_DIE` | `1` | One device across both dies. |
| `EV_SET_DEVICES` | unset | SDK card mask; unset enumerates every card. |
| `TRITON_ALWAYS_COMPILE` | `0` | Reuse the Triton disk cache between runs. |

EVAS enables FlagGems by default and excludes the selectors in
[`flagos_blacklist`](../../vllm_fl/dispatch/config/evas.yaml). Keep the policy
file and the plugin source from the same revision. Clear any inherited
`VLLM_FL_FLAGOS_WHITELIST` before launching EVAS.

`EV_SET_DEVICES` is the only device-selection variable: it takes physical card
numbers as a comma-separated mask, and a group without one belongs to another
job. Inside the mask the process-local ordinals restart at `lpu:0`, so a job
holding cards 8-11 addresses `lpu:0` to `lpu:3`. Only ascending masks have been
characterised, including non-contiguous ones; do not assume that a shuffled
mask is reordered.

## 5. Start a service

```bash
unset VLLM_FL_FLAGOS_WHITELIST
export VLLM_PLUGINS=fl GEMS_VENDOR=evas USE_FLAGGEMS=1
export ENABLE_DOUBLE_DIE=1 EV_SET_DEVICES=0  # physical card mask; 0 is an example

# Qwen3.6-27B-FP8 on one card, the configuration used by the 0.5 gate runs:
vllm serve /models/Qwen3.6-27B-FP8 --served-model-name qwen3.6-27b \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 4096 --max-num-batched-tokens 512 --max-num-seqs 8 \
  --gpu-memory-utilization 0.80 --enforce-eager \
  --no-enable-flashinfer-autotune --no-enable-prefix-caching

# Qwen3.6-35B-A3B-FP8 at util 0.90: the profiler estimate leaves the last
# block short, so pin the KV pool (4.5 GiB carried the gate cases; a short
# probe needs about 1 GiB).
vllm serve /models/Qwen3.6-35B-A3B-FP8 --served-model-name qwen3.6-35b-a3b \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 4096 --max-num-batched-tokens 512 --max-num-seqs 8 \
  --gpu-memory-utilization 0.90 --kv-cache-memory-bytes 4831838208 \
  --enforce-eager --no-enable-flashinfer-autotune --no-enable-prefix-caching
```

Both commands are the ones behind the recorded 0.5 gate and retest runs.

Three settings are fixed by the platform on LPU. `--max-model-len` must be
given explicitly: the default reserves KV cache for the checkpoint's native
window, which does not fit at engine init. `--max-num-seqs` also sizes the
profiling dummy forward, so a large value turns into startup time and memory.
And `--gpu-memory-utilization` has to match the checkpoint: too low yields a
negative KV budget, too high leaves no contiguous block for the driver.

### Deltas against the shipped baseline configs

[`tests/models/qwen3_6`](../../tests/models/qwen3_6) ships baseline
configurations for the same checkpoints (the `*_tp4_*` files are CUDA
baselines). Starting from one of those, apply the following deltas on LPU; the
reasons are in the paragraphs above and below.

| Field | Baseline | LPU |
|---|---|---|
| `model` | `/data/models/Qwen/...` | any absolute path, e.g. `/models/<checkpoint>` |
| `max_model_len` | `8192` | `4096`, given explicitly |
| `gpu_memory_utilization` | `0.95` | `0.80` (27B) or `0.90` (35B, plus a pinned KV pool) |
| `max_num_seqs` | unset | `8` |
| `max_num_batched_tokens` | unset | `512` |
| KV pool size | profiled | `num_gpu_blocks_override 48` (27B TP4) or `--kv-cache-memory-bytes 4831838208` (35B TP4) |
| flashinfer autotune | on by default | off (`--no-enable-flashinfer-autotune`) |
| prefix caching | on by default | off (`--no-enable-prefix-caching`) |
| `skip_mm_profiling` | unset | `true` only for text-only arms on the VL checkpoints; the image arms profile the encoder |
| multimodal caps | unset | `--limit-mm-per-prompt '{"image":8,"video":0}'` and `--mm-processor-kwargs '{"max_pixels":1048576}'` on the image arms |
| serve timeout | `startup_retries` | `REQUEST_TIMEOUT=1800` (one-time kernel JIT) |

Two of those deltas are gate-caliber choices rather than platform hard limits.
Prefix caching is off in every recorded run: prefix reuse across the GDN
recurrent state has not been validated on this line, so a repeated-prefix
workload pays the full prefill instead of a cache hit. Enabling it is
unvalidated, not forbidden. FlashInfer autotune is off because LPU has no
FlashInfer: the O2 default would run a CUDA-only autotune warmup that only
costs startup time (and can fail) without changing any kernel selected here.

The batch caps and the TP4 block override control first-token latency and KV
capacity rather than correctness. `max_num_batched_tokens 512` is also the size
of the init-time profiling dummy forward, so a larger value turns into startup
time and peak memory; it still covers chunked prefill because it is at least
`max_num_seqs`. `max_num_seqs 8` bounds the decode buckets the graph captures.
The TP4 arms pin the KV pool because the profiler estimate is unreliable
there: the 27B arms use `num_gpu_blocks_override 48` and the 35B arms pin by
byte size (`--kv-cache-memory-bytes 4831838208`). Requests beyond the pool wait
in the queue instead of shrinking it mid-run. On the VL checkpoints
`max_pixels 1048576` caps the profiling dummy's score matrix so it fits beside
the weights on device; `image: 8` is the gate fixture ceiling and `video: 0`
reflects that the video path is not adapted.

`trust_remote_code` and `disable_custom_all_reduce` already match. The
`generate` and `serve` prompt fixtures of the baseline files are usable as-is.

Send a request once the service reports ready:

```bash
curl --fail --silent --show-error http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6-27b","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

For tensor parallelism, set `EV_SET_DEVICES` to the allocated cards, one card
per rank, and confirm the `zccl` process group forms on every rank before
starting a model. Multi-card execution needs `flash-evo`; a single card does not
use it.

The collective path is exercised by the TP4 gate below; a standalone CCL smoke
script is not carried on this branch. Each rank prints its `XCCL Init` line
during startup; if a rank cannot form the group, treat it as a host or
firmware problem before revisiting the serve flags, and move the run to a
different 4-card group when one is free.

## 6. Run the acceptance gate

Two layers: the unit suite with the platform skip set, then the serving gate
from [`tools/adaptation-gate-cases`](../../tools/adaptation-gate-cases/README.md).

The standard unit-test caliber sets the platform explicitly (GCU, TXDA and
musa modules then skip at collection):

```bash
FL_TEST_PLATFORM=evas pytest tests/unit_tests
# the official runner injects the same variable:
python tests/run.py --platform evas --scope unit
```

Run the serving gate one mode at a time: start the eager service, run every
scenario, stop it, then start the graph service on a different port. The two
modes never share a card.

```bash
# Terminal 1, from the repository root. Use the environment from section 5.
# TP1 example: EV_SET_DEVICES=0 selects physical card 0. For TP4, remove this
# prefix so the command inherits the four-card allocation (see below).
cd tools/adaptation-gate-cases
MODEL_PATH=/models/Qwen3.6-27B-FP8
EV_SET_DEVICES=0 vllm serve "$MODEL_PATH" --served-model-name "$MODEL_PATH" \
  --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 \
  --max-model-len 4096 --max-num-batched-tokens 512 --max-num-seqs 8 \
  --gpu-memory-utilization 0.80 --no-enable-prefix-caching \
  --no-enable-flashinfer-autotune --trust-remote-code \
  --allowed-local-media-path "$PWD/images" \
  --limit-mm-per-prompt '{"image":8,"video":0}' \
  --mm-processor-kwargs '{"max_pixels":1048576}' --enforce-eager
```

```bash
# Terminal 2, from the repository root, after starting the service.
cd tools/adaptation-gate-cases
MODEL_PATH=/models/Qwen3.6-27B-FP8 PORT=8000 ./run_test.sh
```

For graph mode, omit `--enforce-eager` and use the new port in both terminals.
The TP1 27B arm uses the profiled KV pool. The 27B bf16 arm uses the profiled
KV pool.

For TP4, **remove the `EV_SET_DEVICES=0` prefix** from the Terminal 1 command
above; leaving it pins the service to card 0 and overrides the job's four-card
allocation. Run the TP4 command with the allocated four cards inherited from
the environment (`EV_SET_DEVICES` exported by the job or environment wrapper;
do not add `EV_SET_DEVICES=0`), and set
`--tensor-parallel-size 4 --disable-custom-all-reduce` plus the section 5
KV-pool setting for the checkpoint (`--num-gpu-blocks-override 48` for 27B FP8
or `--kv-cache-memory-bytes 4831838208` for 35B). The 27B FP8 TP4 eager command
is:

```bash
# Inherit the four-card allocation from EV_SET_DEVICES (for example,
# EV_SET_DEVICES=8,9,10,11). Do not add an EV_SET_DEVICES=0 prefix.
cd tools/adaptation-gate-cases
MODEL_PATH=/models/Qwen3.6-27B-FP8
vllm serve "$MODEL_PATH" --served-model-name "$MODEL_PATH" \
  --host 127.0.0.1 --port 8000 --tensor-parallel-size 4 \
  --disable-custom-all-reduce \
  --max-model-len 4096 --max-num-batched-tokens 512 --max-num-seqs 8 \
  --gpu-memory-utilization 0.80 --num-gpu-blocks-override 48 \
  --no-enable-prefix-caching --no-enable-flashinfer-autotune \
  --trust-remote-code --allowed-local-media-path "$PWD/images" \
  --limit-mm-per-prompt '{"image":8,"video":0}' \
  --mm-processor-kwargs '{"max_pixels":1048576}' --enforce-eager
```

For 35B-A3B FP8 TP4, use `--gpu-memory-utilization 0.90
--kv-cache-memory-bytes 4831838208` instead of `--num-gpu-blocks-override 48`.
Keep the original token budgets, image fixtures and quality assertions. The CI
platform descriptor is [`tests/platforms/evas.yaml`](../../tests/platforms/evas.yaml).

### Recorded acceptance

The recorded acceptance for this branch covers TP1 and TP4, FP8 at both and
bf16 at TP4, each in eager and graph mode — twelve arms, 312 requests in
total. Eager arms keep `--enforce-eager`; graph arms drop it, and the platform
captures on TP1 and TP4 with pipeline and data parallelism both set to 1.

### Validated configurations (vLLM 0.32.0)

Coverage of every model / weights / TP / scenario / mode combination. Both
tables below sort by TP, then weights (FP8 before bf16), then model (27B
before 35B-A3B), then mode (eager before graph).

| Model | Weights | TP | Text eager | Text graph | Image eager | Image graph | Mixed eager | Mixed graph |
|---|---|---|---|---|---|---|---|---|
| Qwen3.6-27B | FP8 | TP1 | pass | pass | pass | pass | pass | pass |
| Qwen3.6-35B-A3B | FP8 | TP1 | pass | pass | pass | pass | pass | pass |
| Qwen3.6-27B | bf16 | TP1 | n/a | n/a | n/a | n/a | n/a | n/a |
| Qwen3.6-35B-A3B | bf16 | TP1 | n/a | n/a | n/a | n/a | n/a | n/a |
| Qwen3.6-27B | FP8 | TP4 | pass | pass | pass | pass | pass | pass |
| Qwen3.6-35B-A3B | FP8 | TP4 | pass | pass | partial¹ | partial¹ | pass | pass |
| Qwen3.6-27B | bf16 | TP4 | pass | pass | pass | pass | pass | pass |
| Qwen3.6-35B-A3B | bf16 | TP4 | pass | pass | pass | pass | pass | pass |

`pass` = every case in the cell passes in a recorded run (readings below);
`partial` = the concurrent case passes and the single-image case misses the
expected output (footnote ¹). `n/a` = not applicable because the bf16
checkpoints exceed single-card memory and are TP4-only.
¹ Qwen3.6-35B-A3B-FP8 TP4 image arms pass `image_concurrent_8` (8/8).
The single-image case expects `hello` followed by `vllm`. Both modes return
only `VLLM` in the recorded runs with the default blacklist.

Recorded request results on the EVAS host with the default blacklist.

| Model | Configuration | Result |
|---|---|---|
| Qwen3.6-27B-FP8 | TP1 gate, eager / graph, 5 scenarios | 26/26 each |
| Qwen3.6-35B-A3B-FP8 | TP1 gate, eager / graph, 5 scenarios, pinned KV pool | 26/26 each |
| Qwen3.6-27B-FP8 | TP4 gate, eager / graph, 5 scenarios | 26/26 each |
| Qwen3.6-35B-A3B-FP8 | TP4 gate, eager / graph, 5 scenarios, pinned KV pool | 25/26 each, `image_single` returns `VLLM` only |
| Qwen3.6-27B (bf16) | TP4 gate, eager / graph, 5 scenarios, profiled KV pool | 26/26 each |
| Qwen3.6-35B-A3B (bf16) | TP4 gate, eager / graph, 5 scenarios, pinned KV pool | 26/26 each |

The readings above use the section 5 serve flags. Graph arms omit
`--enforce-eager`. The
35B runs pin the KV pool because the profiler estimate leaves a sub-block
shortfall on a 48 GiB card. The image arms add the multimodal flags listed in
the section 6 serve description; the vision boundaries are described in
[Compatibility boundaries](#compatibility-boundaries).

The TP4 configs set `tensor_parallel_size: 4` and
`disable_custom_all_reduce`, and the driver passes `max_num_batched_tokens 512`.
The Qwen3.6-27B arms use `num_gpu_blocks_override 48`; the Qwen3.6-35B-A3B arms
pin the KV pool with `--kv-cache-memory-bytes 4831838208` (4.5 GiB), the
configuration used for the 35B TP4 gate readings above. Eager arms add
`--enforce-eager`. Graph arms omit it and capture on TP4. The FP8 35B
checkpoint requires `fused_moe` to remain enabled in FlagGems.

## Fallback and failure policy

- **Default policy.** `vllm_fl/dispatch/config/evas.yaml` ships `prefer: flagos`
  with `strict: false`. `VLLM_FL_STRICT=1` enables strict mode for the
  dispatch manager; the default `0` allows fallback between dispatch
  candidates.
- **Before execution.** Selector and availability decisions choose the EVAS
  override, a FlagGems implementation or the reference implementation before
  any kernel writes. These pre-execution fallbacks (including ops on the
  blacklist or providers missing from the installed stack) are independent of
  `strict` and are part of the supported routing.
- **During execution.** With `strict: false`, a dispatch-level implementation
  failure is recorded and the next candidate is tried; with `strict: true`,
  the first failure propagates and no retry is attempted. A failed
  implementation is skipped on later calls.
- **In-place operators.** Dispatch retry of a failed `rms_norm` or rotary
  embedding is suppressed only on AMD today; LPU does not carry that
  in-place guard. Treat an LPU in-place failure as terminal (run with
  `VLLM_FL_STRICT=1` to make this explicit) and do not rely on a second
  implementation retrying the same input buffer.
- **Patch-local fallbacks.** Patches that resolve providers or reference
  implementations outside the dispatch manager (for example GDN, causal
  convolution and RMSNorm/RoPE layout repair) are not governed by `strict`.
  Unsupported features fail fast instead of falling through silently.

## Compatibility boundaries

| Scope item | Boundary |
|---|---|
| Container path | See [Prepare the host](#3-prepare-the-host): the image provides the device stack and the shared source installs run inside it. The image itself is owned outside this repository (see the stack table). |
| Attention types | Decoder-only GQA through `EvasAttentionBackend` is the supported set. MLA and cross/encoder-decoder attention combinations are not validated on this branch. |
| Prefix caching | Not validated across the GDN recurrent state; disabled in every recorded run (`--no-enable-prefix-caching`). Enabling it is unvalidated rather than rejected. |
| Speculative decoding | Not supported on GDN layers: the causal convolution path rejects speculative rotation and APC arguments (`num_accepted_tokens` and block-alignment pointers). |
| FP8 | `Qwen3.6-27B-FP8` and `Qwen3.6-35B-A3B-FP8` are validated at TP1 and TP4; shapes the FP8 Triton kernel declines use the dequantized W8A8 reference. |
| Vision attention | ViT attention routes through the Evas flash kernel first (non-causal BSHD fp16/bf16). The FlagGems `_attn_fwd_kernel` and native SDPA are outside the supported set for ViT, so the explicit matmul/softmax fallback is the supported path, chunked over heads so the fp32 score matrix stays within 256 MiB per chunk; the multimodal pixel cap keeps each call small as well. |
| Vision position-embedding | Runs device-side via substitutions: `math.floor` and `int64` clamps are outside the Evas EmitC path, so the patch uses `linspace` float indices and float-domain clamps; the interpolation runs fully on the device, probed bitwise-identical to the host reference. Restore the plain upstream path once EmitC supports `math.floor` and `int64` clamps. |
| Parallel topology for graph capture | TP1 or TP4 with PP=DP=1. Other parallel topologies run eager automatically. |
| Single-image exact-OCR coverage | The fixture expects `hello` followed by `vllm`. With the default blacklist, Qwen3.6-35B-A3B-FP8 returns both at TP1 and only `VLLM` at TP4 in both modes. The other recorded configurations return both words. |
| Python 3.10 against a 3.11 package | Install needs `--ignore-requires-python`; `pip check` reports the platform's intentional version pins and is not a usable gate. |
| bf16 MoE route | Unquantized bf16 MoE routes through `flaggems_vllm.fused_experts_impl`; FP8 checkpoints use `EvasFP8BlockExperts`. |
| bf16 TP4 graph coverage | Both bf16 checkpoints are validated on TP4 graph with the full five-scenario gate; 27B uses the profiled KV pool and 35B the pinned pool from section 5. |

## CI and image maintenance

The platform descriptor is in place at
[`tests/platforms/evas.yaml`](../../tests/platforms/evas.yaml); it drives both
`python tests/run.py --platform evas` and the `FL_TEST_PLATFORM=evas` pytest
caliber above. The adaptation-gate acceptance recorded above was run manually
against this stack. The runtime image is published (see
[Validated software stack](#validated-software-stack)) and is owned outside
this repository; the serving workflow wiring for evas is still to be
published.

## Troubleshooting

- **If import reports `CXXABI_1.3.15 not found`:** a system `libstdc++` is
  shadowing the conda one. `/usr/lib/x86_64-linux-gnu` on `LD_LIBRARY_PATH` is
  the usual cause; remove that entry and keep only the SDK and `torch_lpu`
  paths.
- **If the KV budget is negative or tiny at startup:** raise
  `--gpu-memory-utilization` for the checkpoint rather than lowering
  `--max-model-len` further.
- **If the last KV block is missing at util 0.90:** the profiler estimate
  leaves a sub-block shortfall on a 48 GiB card (measured on 35B-A3B-FP8). Pin
  the pool with `--kv-cache-memory-bytes`; a short probe needs about 1 GiB,
  the gate cases about 4.5 GiB.
- **Before starting a job:** run the two-tensor smoke check and confirm the
  card is idle with `ev-smi` and `ps`. If a card stays occupied with no owner,
  capture evidence (run log, `ev-smi`, `ps`), release the card lock, and
  escalate for a machine reboot through the console. Device-reset commands are
  never issued on this platform.
- **If an operator silently returns `None`:** the FlagGems list is stale. An
  operator that is eligible but has no override falls back to the reference
  stub instead of raising, so a drift check on the list is worth more than the
  log line.
- **If answers look off but the plumbing checks out:** compare the first-token
  log probabilities against a CPU oracle. LPU log probabilities are quantised,
  so they localise a near-tie but are not a fine-grained numeric reference.
- **If startup logs `AttributeError: module 'datetime' has no attribute
  'UTC'`:** that is the vLLM usage-stats thread on Python 3.10; the thread
  exits, the engine and the request path are unaffected.
