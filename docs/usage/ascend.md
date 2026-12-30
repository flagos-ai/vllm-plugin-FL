# Ascend 910C Deployment Guide

## FlagOS Runtime 2.3.0 on `0.5.0-dev`

The current [Ascend Dockerfile](../../docker/ascend/Dockerfile) builds for
Ascend 910C on Linux/AArch64 with CANN 9.0.0. Shared CI uses the `dev` image
pinned in the [Ascend CI configuration](../../.github/configs/ascend.yml).

| Component | Current 910C image |
| --- | --- |
| Base image | `harbor.baai.ac.cn/flagos-runtime/flagos-runtime-ascend-cann9.0.0-910c:2.3.0` |
| CI image | `harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl:v0.32.0-ascend-dev@sha256:a8075c8286da14886256811fa50802ad9b003492209d4b8d194fec7e777f9dca` |
| Python and vLLM | Python `3.11`, vLLM `0.32.0+flagos` from the FlagOS Ascend index |
| PyTorch and torch-npu | PyTorch `2.10.0+cpu`, torch-npu `2.10.0` |
| FlagTree and Triton | FlagTree `0.7.0+ascend3.5` supplies the active Triton module |
| FlagGems | `5.4.0` from the base image |
| FlagGems-vLLM | `0.3.0.dev20261203` from the FlagOS daily index |
| Native collectives | HCCL from CANN `9.0.0` and FlagCX `0.14.0+cann9.0.0.910c` from the base image |

The Dockerfile installs vLLM and FlagGems-vLLM in the `base` stage.
It sets `PYTHONPATH=/opt/triton` for the pip installs to retain the
FlagTree-provided Triton. The `dev` stage adds development and test tools.
The `test` stage inherits the runtime from `base`.

```bash
# Pull the image used by CI.
docker pull harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl:v0.32.0-ascend-dev@sha256:a8075c8286da14886256811fa50802ad9b003492209d4b8d194fec7e777f9dca

# Or build the dev image on a Linux/AArch64 Docker host.
./docker/build.sh --platform ascend --target dev
```

For CI, the setup script installs the checked-out plugin in editable mode
with `pip install --no-build-isolation --no-deps -e .`. For deployment,
mount a matching plugin wheel and install it in the container with
`python -m pip install --no-deps /plugin-wheels/vllm_plugin_fl-*.whl`.

Before using Runner V2, verify that the installed FlagGems-vLLM package
exports `v2_apply_penalties`, `v2_apply_temperature`, and `v2_gumbel_rng`.
The pinned `0.3.0.dev20261203` wheel provides these exports, so Runner V2
works with the image as built.

Shared CI sets `VLLM_USE_V2_MODEL_RUNNER=1` in its Ascend container
options. Set the same variable when running the
[serving examples](../../docker/ascend/README.md#inference-smoke-tests)
with the current image. The examples cover eager execution and
`FULL_DECODE_ONLY` with native HCCL. With the variable unset, vLLM 0.32
selects V2 for supported configurations and can select V1 for features such
as suffix speculative decoding.

## Historical FlagCX validation on vLLM 0.32.0+empty

These results were recorded with the
[published 910C release based on FlagOS 2.2.0](../../docker/ascend/README.md#deploy-the-published-image)
and its matching plugin wheel.

### Optional FlagCX device collectives on vLLM 0.32.0

Use a FL wheel built from a checkout with FlagCX wheel-layout support. On
the CANN 9.0.0, CPython 3.11 AArch64 image, use the official
`0.14.1+cann9.0.0.910c` wheel. Its Python API matches
[FlagCX v0.14.1 source](https://github.com/flagos-ai/FlagCX/tree/995985bba3e08eba8a0acb6990f72961988c8867).

Download the wheel on the host, verify its checksum, and extract the paired
C API and native library. This avoids loading the wheel's Torch backend
initializer.

```bash
wheel=flagcx-0.14.1+cann9.0.0.910c-cp311-cp311-linux_aarch64.whl
export FLAGCX_DIR="$PWD/flagcx-0.14.1/flagcx"
curl --fail --location --output "$wheel" \
  "https://resource.flagos.net/repository/flagos-pypi-ascend/packages/flagcx/0.14.1+cann9.0.0.910c/$wheel" &&
printf '%s  %s\n' \
  e785696c15927a8b7ff695be9886f5d0fb399fe7495ba5ab9cee088bf1d3cd2e "$wheel" \
  | sha256sum --check &&
python3 - "$wheel" "$FLAGCX_DIR" <<'PY'
import sys
from pathlib import Path
from zipfile import ZipFile

root = Path(sys.argv[2])
with ZipFile(sys.argv[1]) as wheel:
    for name in ("api.py", "lib/libflagcx.so"):
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(wheel.read(f"flagcx/{name}"))
PY
```

Select two idle physical 910C NPUs and set `NPU_IDS` to their comma-separated
IDs. Add these options when launching with the Ascend Docker runtime.

```bash
-v "$FLAGCX_DIR:/opt/FlagCX:ro" \
-e FLAGCX_PATH=/opt/FlagCX \
-e ASCEND_VISIBLE_DEVICES="$NPU_IDS" \
-e VLLM_USE_V2_MODEL_RUNNER=1
```

`FLAGCX_PATH` selects the FL FlagCX device communicator. PyTorch's NPU
process groups still use HCCL, and the FlagCX communicator exchanges its
unique ID over the CPU Gloo group. With the wheel layout, the
[Ascend FlagCX stream patch](../../vllm_fl/dispatch/backends/vendor/ascend/patches/flagcx.py)
submits all-reduce on a dedicated NPU stream. Events join that stream to
the calling stream for graph capture and replay. Leave
`FLAGCX_PATH` unset to select native HCCL tensor-parallel collectives.

Inside the container, keep the default HCCL expansion mode. For a Qwen3-0.6B
TP2 graph smoke, use the same model mount as the
[serving examples](../../docker/ascend/README.md#inference-smoke-tests).

```bash
unset HCCL_OP_EXPANSION_MODE
export VLLM_PLUGINS=fl VLLM_FL_PLATFORM=ascend VLLM_USE_V2_MODEL_RUNNER=1
export USE_C_EXTENSION=0 USE_FLAGGEMS=0 GLOO_SOCKET_IFNAME=lo
export VLLM_LOGGING_LEVEL=DEBUG VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800

vllm serve /models/Qwen3-0.6B \
  --served-model-name qwen3-0.6b --host 127.0.0.1 --port 7023 \
  --tensor-parallel-size 2 --dtype bfloat16 \
  --max-model-len 2048 --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.3 --max-num-seqs 4 --disable-custom-all-reduce \
  --compilation-config '{"mode":"NONE","backend":"eager","cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4],"max_cudagraph_capture_size":4}' \
  --no-enable-chunked-prefill --no-async-scheduling --no-enable-prefix-caching
```

For the eager comparison, replace the compilation configuration with
`--enforce-eager`. For the graph run, wait for `/v1/models` to return HTTP
200, then send the completion request in the serving examples. Check both
ranks for the live FlagCX communicator, the mapped
`/opt/FlagCX/lib/libflagcx.so`, and native `NPUGraph` captures. Look for
`Ascend V2 graph replayed` log entries during the request.

Acceptance on two 910C NPUs with the default HCCL expansion mode used
the final FL wheel, vLLM `0.32.0+empty`, and the official FlagCX C API
and library. Eager FP32 all-reduce and all-gather were exact on both ranks.
Each rank captured two dependent all-reduces in one `NPUGraph` and
verified exact results for two replays with fresh inputs.

The Qwen3-0.6B BF16 TP2 offline test used `GPUModelRunnerFLV2` and the
active FlagCX communicator on both ranks. Eager and `FULL_DECODE_ONLY`
generated identical token IDs and text for greedy batches of 1, 2, and 4
requests, with 20 output tokens per request. Both ranks captured all
three sizes and recorded 19 request replays per size after startup.

#### Earlier FlagCX v0.13.0 smoke

The earlier [FlagCX v0.13.0 revision](https://github.com/flagos-ai/FlagCX/tree/0beba7aa7e76cc0885a9929f1975857bcd310d5e)
was built with `make USE_ASCEND=1`. The standalone smoke on two 910C NPUs
used CANN 9.0.0, vLLM `0.32.0+empty`,
and the accepted FL wheel `0.5.0.dev0+ascend032v2graphg4`. The tested
`libflagcx.so` SHA256 was
`47a9ea1afce45ab6002c8ca095229772b76b54fe90188778b5bc80a86a186ab6`.

| Check | Result on both ranks |
| --- | --- |
| FlagCX initialization | Loaded the mounted native library and initialized both communicators over a CPU Gloo group. |
| Eager `all_reduce` | Exact FP32 sum `[3, 5, 7, 9]`. |
| Eager `all_gather` | Exact FP32 output `[1, 2, 3, 4, 2, 3, 4, 5]`. |
| FlagCX `all_reduce` in `NPUGraph` | Capture ended with ACL error `107025`. The runtime reported a stream that had not joined the original capture stream. |

The standalone eager run exited 0 on both ranks.

## Validate FlagGems on Runtime 2.3.0

Use this combination to check the Ascend operator policy on one 910C.
The development image includes vLLM `0.32.0+flagos`, CANN `9.0.0`,
FlagTree `0.7.0+ascend3.5` and FlagGems-vLLM `0.3.0.dev20261203`.
It ships with FlagGems `6145ad566`. The steps below replace only FlagGems
with [`f0a14dd1`](https://github.com/flagos-ai/FlagGems/commit/f0a14dd1ad83c3ecc69d6ac49ae85b6b7545763c),
which includes the [empty-index fix](https://github.com/flagos-ai/FlagGems/pull/11748).

Download the pinned source archive on a machine with GitHub access.
For an offline 910C host, copy the archive to your home directory on that host.

```bash
FLAGGEMS_COMMIT=f0a14dd1ad83c3ecc69d6ac49ae85b6b7545763c
curl -fsSL "https://api.github.com/repos/flagos-ai/FlagGems/tarball/$FLAGGEMS_COMMIT" \
  -o "$HOME/FlagGems-910c.tar.gz"
```

From the plugin checkout on the 910C host, select an idle NPU and start
a temporary container.

```bash
IMAGE=harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl@sha256:edd02333e40268d303c5f6281f5a64912c19ae25fb83b29c5a6d8d250c3ff06d
NPU_ID=0
docker run --rm -it --privileged --ipc=host \
  -e ASCEND_RT_VISIBLE_DEVICES="$NPU_ID" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  --mount "type=bind,src=$HOME/FlagGems-910c.tar.gz,dst=/tmp/FlagGems.tar.gz,readonly" \
  -v "$PWD:/work" -w /work "$IMAGE" bash
```

Inside the container, check the source revision before installing it.
The archive has no Git tags, so the build uses a local version label.
Keep the image's existing dependencies, including the Triton supplied by FlagTree.

```bash
set -eu
FLAGGEMS_COMMIT=f0a14dd1ad83c3ecc69d6ac49ae85b6b7545763c
archive=/tmp/FlagGems.tar.gz
test "$(gzip -dc "$archive" | git get-tar-commit-id)" = "$FLAGGEMS_COMMIT"
SETUPTOOLS_SCM_PRETEND_VERSION="5.5.0rc2.dev20261214+g${FLAGGEMS_COMMIT:0:9}" \
  python -m pip install --no-index --no-build-isolation --no-deps --force-reinstall "$archive"
python -m pip install --no-index --no-build-isolation --no-deps -e .

export VLLM_PLUGINS=fl USE_FLAGGEMS=1 VLLM_USE_V2_MODEL_RUNNER=1
export TRITON_ALL_BLOCKS_PARALLEL=1
python -m pytest -q tests/unit_tests/dispatch/test_ascend_flaggems_reenabled.py \
  -k 'ne_inplace or index_select or biased_vision_linear'
```

Expect five passing cases. The [Ascend policy](../../vllm_fl/dispatch/config/ascend.yaml)
keeps `ne_.Tensor` native because the pinned kernel can overwrite adjacent
elements in a strided view. The scalar overload stays enabled. A bare
`ne_` exclusion would disable both. FlagGems also handles `index_select`,
including empty indices. Keep `TRITON_ALL_BLOCKS_PARALLEL=1` for the BF16
vision projection check with this policy.

## Historical vLLM 0.28.0 recipe

This guide starts an OpenAI-compatible vLLM inference service on Huawei
Ascend 910C. It follows the NVIDIA deployment guide's prebuilt-image workflow,
using the Ascend stack validated by this repository. The example uses one 910C
and Qwen3-0.6B; choose other free device IDs and a larger tensor-parallel size
for larger models.

## Validated software stack

| Component | Validated version or configuration |
|---|---|
| Prebuilt CI image | `harbor.baai.ac.cn/plugin/vllm-plugin-fl:ascend-vllm0.28.0-a3-ci-20260922-r5-gas-clean` |
| Image manifest | `sha256:d80f4616b04fda507ce6d9dc54d36983d4ef134730bb9305b45409931260d688` |
| Plugin source and dispatch policy | `9a7eaf1191999422682bf5c6d1cf7b3f88d253b5` |
| Base image | `quay.io/ascend/vllm-ascend:v0.20.2rc1-a3` |
| CANN | `9.0.0` |
| Python | `3.11.15` on aarch64 |
| PyTorch / torch-npu | `2.10.0+cpu` / `2.10.0` |
| vLLM | `0.28.0+empty` |
| FlagTree / Triton | `0.6.2a1+ascend3.5` / `3.5.1` (Triton supplied by FlagTree) |
| FlagGems | commit `3b406c36212744b98b9720bf6d0a5387c09fe96b` |
| cann-shmem / NumPy | `1.6.0` / `1.26.4` |

The checked-in [Ascend dispatch policy](../../vllm_fl/dispatch/config/ascend.yaml)
loads automatically. Keep it and the plugin checkout on the same revision.
The CI image contains the validated runtime, but its packaged plugin wheel
predates some changes in this guide. Step 5 builds and installs a non-editable
wheel from the selected plugin revision without changing runtime dependencies.
For build details, see the
[Ascend image guide](../../docker/ascend/README.md).

### FlagGems execution mode

The validated image uses FlagGems's Python/Triton operators with
`USE_C_EXTENSION=0` and `flag_gems.config.use_c_extension == False`. The
installation in the Ascend Dockerfile needs no C++ extension:

```bash
python -m pip install --no-build-isolation --no-deps /workspace/FlagGems
```

`use_c_extension` is a FlagGems runtime flag. Enabling it requires building
the optional C++ extension for NPU and setting `USE_C_EXTENSION=1` before
importing FlagGems. See the pinned
[FlagGems source-installation instructions](https://github.com/flagos-ai/FlagGems/blob/3b406c36212744b98b9720bf6d0a5387c09fe96b/docs/content/en/getting-started/install.md#331-install-with-c-extension)
for the build dependencies and the `FLAGGEMS_BACKEND=NPU` and
`FLAGGEMS_BUILD_C_EXTENSIONS=ON` options. That optional mode has not been
validated by this deployment recipe; keep `USE_C_EXTENSION=0` to reproduce
the tested stack.

## 1. Check the host

The host needs a working CANN driver, Docker, and an Ascend container runtime.
The commands below use a runtime registered as `ascend`, as on the validated
910C host. Confirm its name and select free physical NPU IDs before starting:

```bash
npu-smi info
docker version
docker info --format '{{json .Runtimes}}'
test -e /dev/davinci_manager
test -f /etc/ascend_install.info
```

Set the visible devices explicitly. `0` is an example; use the devices
assigned on your host. For tensor parallelism, the number of selected devices
must match `TP_SIZE`.

```bash
export NPU_IDS=0
export TP_SIZE=1
```

The example uses a privileged task container, matching the working 910C
configuration. If your host uses different driver or runtime paths, adjust
the mounts in steps 4 and 5 to match its Ascend installation.

## 2. Prepare the repository and model

The executable example pins the reviewed PR #487 runtime commit. Fetch the PR
ref before checking out that immutable revision; its checked-in Ascend policy
is the policy paired with the image runtime above. Provision model weights on
the host outside the container:

```bash
git clone https://github.com/flagos-ai/vllm-plugin-FL.git
cd vllm-plugin-FL
git fetch origin refs/pull/487/head
export PLUGIN_REVISION=9a7eaf1191999422682bf5c6d1cf7b3f88d253b5
git checkout --detach "$PLUGIN_REVISION"
test "$(git rev-parse HEAD)" = "$PLUGIN_REVISION"
test -f vllm_fl/dispatch/config/ascend.yaml

export REPO_DIR="$PWD"
export MODEL_DIR=/data/models/Qwen3-0.6B
test -f "$MODEL_DIR/config.json"
```

The single-NPU example below follows the validated Qwen3-0.6B eager settings.
The shared Ascend CI also validates Qwen3.6-27B and Qwen3.6-35B-A3B on two
910C NPUs for offline and serving E2E. Those models need their own weights,
`TP_SIZE=2`, and the memory/length settings in
[`tests/platforms/ascend.yaml`](../../tests/platforms/ascend.yaml).

## 3. Pull the validated image

Authenticate interactively if Harbor requires it; keep registry credentials
out of scripts and shell history.

```bash
docker login harbor.baai.ac.cn

export IMAGE=harbor.baai.ac.cn/plugin/vllm-plugin-fl@sha256:d80f4616b04fda507ce6d9dc54d36983d4ef134730bb9305b45409931260d688
docker pull "$IMAGE"
docker image inspect "$IMAGE" --format '{{json .RepoDigests}}'
```

For an exact reproduction, pull the image by the manifest digest in the table
after confirming the registry still exposes it. The tag may be republished
independently of this repository.

## 4. Verify the image runtime

This checks NPU access and the pinned empty-vLLM stack before loading a model.
FlagTree must own the `triton` module; a separately installed `triton` or
`triton-ascend` distribution is not part of the validated image.

```bash
docker run --rm \
  --runtime=ascend --privileged --network=host --ipc=host \
  -e ASCEND_RT_VISIBLE_DEVICES="$NPU_IDS" \
  -e USE_C_EXTENSION=0 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  --entrypoint /bin/bash "$IMAGE" -lc '
set -euo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
python - <<PY
from importlib.metadata import PackageNotFoundError, version
import torch  # Initialize torch_npu before FlagTree's Triton backend discovery.
import triton
import flag_gems
from flag_gems.config import use_c_extension

expected = {
    "vllm": "0.28.0+empty",
    "torch": "2.10.0+cpu",
    "torch-npu": "2.10.0",
    "flagtree": "0.6.2a1+ascend3.5",
    "cann-shmem": "1.6.0",
    "numpy": "1.26.4",
}
for name, pinned in expected.items():
    actual = version(name)
    assert actual == pinned, (name, actual, pinned)
    print(f"{name}={actual}")
assert triton.__version__.startswith("3.5.1"), triton.__version__
for name in ("triton", "triton-ascend"):
    try:
        installed = version(name)
    except PackageNotFoundError:
        continue
    raise RuntimeError(f"Remove standalone {name}=={installed}; use FlagTree")
print(f"Triton={triton.__version__} (from FlagTree)")
assert flag_gems.vendor_name == "ascend", flag_gems.vendor_name
assert not use_c_extension, "Use USE_C_EXTENSION=0 for the validated Ascend stack"
print("FlagGems=Ascend Python/Triton operators (C++ extension disabled)")
PY
'
```

## 5. Start the inference service

The command builds a wheel from the selected plugin revision and installs it
non-editably without resolving dependencies. It checks that the installed
module and Ascend dispatch policy come from site-packages, rather than the
mounted checkout. Shared CI uses an editable checkout for pull-request tests;
this deployment path validates the package that will be delivered.

```bash
docker run --rm -d \
  --name vllm-fl-ascend \
  --runtime=ascend --privileged --network=host --ipc=host \
  --hostname vllm-plugin-fl \
  --ulimit nofile=65535:65535 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v "$REPO_DIR:/workspace/vllm-plugin-FL" \
  -v "$MODEL_DIR:/models/Qwen3-0.6B:ro" \
  -e VLLM_PLUGINS=fl \
  -e VLLM_FL_PLATFORM=ascend \
  -e USE_C_EXTENSION=0 \
  -e PLUGIN_REVISION="$PLUGIN_REVISION" \
  -e ASCEND_RT_VISIBLE_DEVICES="$NPU_IDS" \
  -e GLOO_SOCKET_IFNAME=lo \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 \
  -e TP_SIZE="$TP_SIZE" \
  --entrypoint /bin/bash "$IMAGE" -lc '
set -euo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /workspace/vllm-plugin-FL
python -m pip wheel --no-build-isolation --no-deps \
  --wheel-dir /tmp/vllm-fl-wheels .
python -m pip install --no-deps --force-reinstall \
  /tmp/vllm-fl-wheels/vllm_plugin_fl-*.whl
cd /tmp
python - <<PY
from importlib.resources import files
from pathlib import Path
import os
import torch  # Initialize torch_npu before importing the FL plugin.
import vllm_fl
from vllm_fl.version import git_version

module_path = Path(vllm_fl.__file__).resolve()
assert "site-packages" in str(module_path), module_path
policy = files("vllm_fl.dispatch.config").joinpath("ascend.yaml")
assert policy.read_bytes() == Path(
    "/workspace/vllm-plugin-FL/vllm_fl/dispatch/config/ascend.yaml"
).read_bytes()
assert git_version != "Unknown" and os.environ["PLUGIN_REVISION"].startswith(git_version)
print(f"Installed plugin: {module_path}")
PY
exec vllm serve /models/Qwen3-0.6B \
  --served-model-name qwen3-0.6b \
  --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size "$TP_SIZE" \
  --dtype bfloat16 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.3 \
  --enforce-eager \
  --no-enable-chunked-prefill \
  --no-async-scheduling \
  --no-enable-prefix-caching \
  --trust-remote-code
'
```

`--network=host` makes the service's `127.0.0.1:8000` endpoint available on
the host loopback interface. For remote clients, choose an appropriate bind
address and network policy. `GLOO_SOCKET_IFNAME=lo` is for a single-host job;
multi-host jobs need an interface reachable by every rank. Eager execution is
the supported deployment setting here. NPU graph execution is experimental
and is outside this guide's startup recipe.

## 6. Verify inference

Follow startup logs in one terminal:

```bash
docker logs -f vllm-fl-ascend
```

Wait for the endpoint in another terminal:

```bash
for attempt in $(seq 1 120); do
  if curl --silent --fail http://127.0.0.1:8000/v1/models >/dev/null; then
    echo "service is ready"
    break
  fi
  if ! docker inspect -f '{{.State.Running}}' vllm-fl-ascend 2>/dev/null \
      | grep -q true; then
    docker logs vllm-fl-ascend
    exit 1
  fi
  if [ "$attempt" -eq 120 ]; then
    echo "service did not become ready" >&2
    docker logs vllm-fl-ascend
    exit 1
  fi
  sleep 5
done
```

Send a deterministic completion request:

```bash
curl --fail http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3-0.6b",
    "prompt": "The capital of France is",
    "temperature": 0,
    "max_tokens": 16
  }'
```

The deployment is working when `/v1/models` returns HTTP 200 and the
completion has non-empty `choices[0].text` without a server-side error.
Stop this example with `docker stop vllm-fl-ascend`.

## 7. Optional: enable FlagCX device collectives

The published image does **not** bundle FlagCX. The separately validated
FlagCX v0.13.0 configuration mounted a built FlagCX core library and set
`FLAGCX_PATH`. It used HCCL for PyTorch process groups and FlagCX's C API for
tensor-parallel device collectives; the FlagCX Torch plugin was not installed.
The validated FlagCX setup covers TP2 eager inference and two-rank
`all_reduce`, `all_gather`, `all_gatherv`, and `reduce_scatterv`. Pipeline
and expert parallelism have not been validated.

Build the v0.13.0 core for Ascend in an environment with CANN development
headers, following the [FlagCX build instructions](https://github.com/flagos-ai/FlagCX/blob/v0.13.0/docs/getting_started.md).
The validated build used `make USE_ASCEND=1`; ensure its development
dependencies, including `nlohmann/json.hpp`, are present. Then verify:

```bash
export FLAGCX_DIR=/path/to/FlagCX
test -f "$FLAGCX_DIR/build/lib/libflagcx.so"
```

For a TP2 run, select two free NPUs and set `TP_SIZE=2`. Add these options to
the `docker run` command in step 5, before `--entrypoint`:

```bash
-v "$FLAGCX_DIR:/opt/FlagCX:ro" \
-e FLAGCX_PATH=/opt/FlagCX \
```

Keep the same plugin checkout inside the container. Do not install the FlagCX
Torch plugin to reproduce this tested NPU path; `FLAGCX_PATH` is enough to
select the plugin's FlagCX device communicator.

## 8. Build the same stack from the official base image

When the prebuilt Harbor image is unavailable, use the vLLM 0.28.0
checkout pinned in step 2 to build its Ascend Dockerfile on an aarch64 machine. It starts from the base image in the table,
removes the inherited vLLM 0.20.2 installation, and installs upstream vLLM
0.28.0 with `VLLM_TARGET_DEVICE=empty` plus the pinned FlagTree and FlagGems
stack. Give the local build an explicit tag:

```bash
docker/build.sh \
  --platform ascend \
  --target ci \
  --image-name vllm-plugin-fl \
  --image-tag ascend-vllm0.28.0-local

export IMAGE=vllm-plugin-fl:ascend-vllm0.28.0-local
```

Run step 4 before serving. The Dockerfile prepares the runtime and CI tools
but does not install this repository's current plugin wheel. Use the step 5
wheel build, or publish a separate release image with that fixed wheel. The
[Ascend image guide](../../docker/ascend/README.md) documents build constraints and
the known OpenCV/NumPy dependency conflict in this pinned stack.

## Troubleshooting

- **No NPU inside the container:** inspect `npu-smi info`,
  `ASCEND_RT_VISIBLE_DEVICES`, the Ascend runtime, driver mounts, and device
  access. The validated task container uses `--privileged`.
- **Wrong vLLM or Triton version:** rerun step 4. Non-NVIDIA devices require
  `vllm==0.28.0+empty`; FlagTree supplies Triton 3.5.1 without a standalone
  `triton` or `triton-ascend` distribution.
- **Plugin not active:** check `VLLM_PLUGINS=fl`, `VLLM_FL_PLATFORM=ascend`,
  the wheel installation in step 5, and the platform activation in container logs.
- **Out of memory:** choose free NPUs, lower `--max-model-len` or
  `--gpu-memory-utilization`, or use a supported tensor-parallel size.
- **First request is slow:** FlagTree kernels may JIT compile during warm-up.
  Check logs before treating that delay as a failure.
- **FlagCX initialization fails:** verify `FLAGCX_PATH` points to the mounted
  v0.13.0 source tree containing `build/lib/libflagcx.so`. Leave the variable
  unset when using the default HCCL-only path.
