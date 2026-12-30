# Kunlunxin P800 on `0.5.0-dev`

## Published CI image requirements

| Component | Requirement |
|-----------|-------------|
| Accelerator | Kunlunxin P800 OAM (x86_64) |
| Host driver | `5.0.21.47` |
| Container XPU runtime (XRE) | `5.37.1` |
| Python | 3.10 with the FlagOS wheel and matching Kunlunxin runtime packages |
| vLLM | `0.32.0+flagos` wheel for Python 3.10 and XRE 5.37.1 |
| PyTorch | `2.9.0+cu129` from the official FlagOS Runtime |
| FlagTree and Triton | FlagTree `0.7.0+xpu3.6`, Triton `3.6.0` |
| FlagGems | `5.5.0.dev20261129` |
| FlagGems-vLLM | `0.3.0.dev20261129` plus the pinned Kunlunxin Runner V2 provider source (`8ae5c22f`) in the image recipe |
| FlagCX | `0.14.1+xre5.37.1` for tensor-parallel inference |

The published CI image includes the stack above and the dependencies needed to
install the plugin from your checkout. Its Python is in `/flagos/bin`.

## Pull the runtime image

```sh
KUNLUNXIN_IMAGE=harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl:v0.32.0-kunlunxin-dev
docker pull "$KUNLUNXIN_IMAGE"
```

Build the CI image with `bash docker/build.sh --platform kunlunxin --target ci`.
The recipe uses the FlagOS Runtime 2.2.0 base image
(`harbor.baai.ac.cn/flagos-runtime/flagos-runtime-kunlunxin-xre5.37.1:2.2.0`)
with Python 3.10. It installs `flagcx==0.14.1+xre5.37.1` from the Kunlunxin
index because the Runtime does not ship the Python 3.10 `flagcx` package,
installs FlagGems-vLLM from the daily index, and replaces it with the pinned
Kunlunxin provider source commit `8ae5c22f` that carries the P800 Runner V2
sampling and grammar ops. It then installs `vllm==0.32.0+flagos`. The plugin
still requires the legacy `xtorch_ops` API for Kunlunxin attention, as tracked
in [build-infra #2180](https://github.com/flagos-ai/build-infra/issues/2180).
CI installs only the Python-only plugin from the checkout.

## Start a service

Use the prepared CI image, build and install the plugin from the checkout you
want to run, and select four available cards. Mount the model directory read-only.

```sh
docker run --rm -it --ipc=host \
  --device /dev/xpuctrl --device /dev/xpu0 --device /dev/xpu1 \
  --device /dev/xpu2 --device /dev/xpu3 \
  -p 127.0.0.1:8000:8000 -v /data/models:/data/models:ro \
  --entrypoint /bin/bash "$KUNLUNXIN_IMAGE"
```

In the container's Bash session, run `source .github/scripts/kunlunxin/setup.sh`
from a mounted or cloned checkout after setting `GEMS_VENDOR=kunlunxin`,
`VLLM_PLUGINS=fl` and `CUDA_VISIBLE_DEVICES` to your four allocated cards. Start
the service from that same session.

```sh
export GEMS_VENDOR=kunlunxin
export VLLM_PLUGINS=fl
export USE_FLAGGEMS=1
export CUDA_VISIBLE_DEVICES=0,1,2,3
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
PORT=8000
vllm serve /data/models/Qwen/Qwen3.6-27B --served-model-name qwen3.6-27b \
  --host 0.0.0.0 --port "$PORT" --tensor-parallel-size 4 \
  --dtype bfloat16 --max-model-len 16384 --max-num-seqs 256 \
  --block-size 128 --gpu-memory-utilization 0.7 --enforce-eager
```

Send a request from the host after startup.

```sh
curl --fail --silent --show-error http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6-27b","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

The [Kunlunxin dispatch configuration](../../vllm_fl/dispatch/config/kunlunxin.yaml)
defines operator routing. The launch above uses the [P800 CI profile](../../tests/platforms/kunlunxin.yaml).
Tensor parallelism uses the FlagCX package installed in the application image.
To use a FlagCX source build, set its path inside the container before sourcing
`setup.sh` and starting the service.

```sh
export FLAGCX_PATH=/path/to/FlagCX
export LD_LIBRARY_PATH="$FLAGCX_PATH/build/lib:/opt/kunlun/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## Validation

The published Python 3.10 CI image served Qwen3.6-35B-A3B with BF16,
FlagCX TP4 and the default Runner V2 in eager mode. Installing the plugin
with the command above left the preinstalled package versions unchanged.
The chat request returned HTTP 200 with Paris as the answer.

Run the [P800 device check](../../.github/scripts/kunlunxin/check.sh) first to
verify that four P800 cards are available. CI runs this check before installing
the checkout.

The Kunlunxin CI matrix runs offline inference and OpenAI-compatible serving
for Qwen3.6-27B and Qwen3.6-35B-A3B with BF16 and FlagCX TP4 in both eager
and graph modes. The [adaptation gate](../../tools/adaptation-gate-cases/README.md)
exercises 26 text, image and mixed requests for each model and mode.

The 27B TP4 inference cases also verify that Mamba `align` produces identical
greedy tokens across a block boundary with a cold cache and a reused prefix.
Run the separate hardware regression to compare against prefix caching
disabled as well:

```sh
FL_TEST_PLATFORM=kunlunxin FL_TEST_DEVICE=p800 VLLM_USE_V2_MODEL_RUNNER=1 \
  python -m pytest -q -s tests/e2e_tests/inference/test_kunlunxin_mamba_align.py
```

Speculative decoding with Mamba `align` is unsupported on P800. For
speculative decoding with these hybrid models, disable prefix caching.

Graph mode uses native full-decode graph capture with batch sizes up to
eight. Prefill and larger batches run eagerly. The platform disables
torch.compile and async scheduling. Pass `--enforce-eager` to disable
decode capture.
