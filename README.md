# vllm-plugin-FL

vllm-plugin-FL is a plugin for the [vLLM](https://github.com/vllm-project/vllm) inference/serving framework, built on FlagOS's unified multi-chip backend — including the unified operator library [FlagGems](https://github.com/flagos-ai/FlagGems) and the unified communication library [FlagCX](https://github.com/flagos-ai/FlagCX). It extends vLLM's capabilities and performance across diverse hardware environments. Without changing vLLM's original interfaces or usage patterns, the same command can run model inference/serving on different chips.

## Adaptation Gate

The adaptation gate validates text, image, and mixed text-image requests across
the required models in both eager and graph modes. See the
[adaptation gate cases](./tools/adaptation-gate-cases/README.md) for the test
matrix, scenarios, and usage.

## Version Compatibility

| vllm-plugin-FL Branch | Community vLLM Version |
|-----------------------|------------------------|
| [`release/0.2`](https://github.com/flagos-ai/vllm-plugin-FL/tree/release/0.2) | [v0.20.2](https://github.com/vllm-project/vllm/tree/v0.20.2) |
| [`0.3.1`](https://github.com/flagos-ai/vllm-plugin-FL/tree/0.3.1) | [v0.24.0](https://github.com/vllm-project/vllm/tree/v0.24.0) |
| [`0.4.0-dev`](https://github.com/flagos-ai/vllm-plugin-FL/tree/0.4.0-dev) | [v0.28.0](https://github.com/vllm-project/vllm/tree/v0.28.0) |
| [`main`](https://github.com/flagos-ai/vllm-plugin-FL/tree/main) (default) | [v0.32.0](https://github.com/vllm-project/vllm/tree/v0.32.0) |

When cloning for an older vLLM version, pass the matching branch from the
table to `git clone`. For example, use `--branch 0.4.0-dev` for vLLM 0.28.0.

This maintenance branch (`0.3.1`) targets vLLM **0.24.0**. The
[supported models and chips](#supported-models-and-chips) and
[quick start](#quick-start) below apply to this version.

### vLLM 0.32.0 platform support

For vLLM **0.32.0**, use the default [`main` branch](https://github.com/flagos-ai/vllm-plugin-FL/tree/main).
The guides below describe the images, dependencies, models, and execution
settings for each platform on `main`.

| Platform | Documented hardware | Deployment guide on `main` |
|----------|---------------------|-------------------------------|
| NVIDIA | CUDA GPUs, including A100 and H20 | [NVIDIA](https://github.com/flagos-ai/vllm-plugin-FL/blob/main/docs/usage/nvidia.md) |
| Ascend | 910C | [Ascend](https://github.com/flagos-ai/vllm-plugin-FL/blob/main/docs/usage/ascend.md) |
| MetaX | C550 | [MetaX](https://github.com/flagos-ai/vllm-plugin-FL/blob/main/docs/usage/metax.md) |
| T-Head | PPU ZW810E | [T-Head](https://github.com/flagos-ai/vllm-plugin-FL/blob/main/docs/usage/thead.md) |
| Iluvatar | CoreX BI-V150 | [Iluvatar](https://github.com/flagos-ai/vllm-plugin-FL/blob/main/docs/usage/iluvatar.md) |
| Enflame | S60 | [Enflame](https://github.com/flagos-ai/vllm-plugin-FL/blob/main/docs/usage/enflame.md) |
| Moore Threads | MUSA S5000 | [MUSA](https://github.com/flagos-ai/vllm-plugin-FL/blob/main/docs/usage/musa.md) |
| Hygon | BW1000 | [Hygon](https://github.com/flagos-ai/vllm-plugin-FL/blob/main/docs/usage/hygon.md) |
| Kunlunxin | P800 | [Kunlunxin](https://github.com/flagos-ai/vllm-plugin-FL/blob/main/docs/usage/kunlunxin.md) |
| AMD | Radeon PRO W7900D (gfx1100) | [AMD](https://github.com/flagos-ai/vllm-plugin-FL/blob/main/docs/usage/amd.md) |
| Sunrise | PTPU | [Sunrise](https://github.com/flagos-ai/vllm-plugin-FL/blob/main/docs/usage/sunrise.md) |
| Tsingmicro | TX8110 / TXDA 81 | [Tsingmicro](https://github.com/flagos-ai/vllm-plugin-FL/blob/main/docs/usage/tsingmicro.md) |
| EVAS | E100 / E200 | [EVAS](https://github.com/flagos-ai/vllm-plugin-FL/blob/main/docs/usage/evas.md) |

## Supported Models and Chips

In theory, vllm-plugin-FL can support all models available in vLLM, as long as no unsupported operators are involved. The tables below summarize the current support status of end-to-end verified models and chips, including both fully supported and in-progress ("Merging") entries.

### Supported Models

| Model | Status | Reference |
|-------|--------|-----------|
| CosyVoice3 speech LLM (BF16) | Merging (Ascend A2; TP1, eager / FULL decode; speech tokens only) | [example](./examples/cosyvoice3_llm.py) |
| Qwen3.5-397B-A17B | Supported | [example](./examples/qwen3_5_offline_inference.py) |
| Qwen3-Next-80B-A3B | Supported | [example](./examples/qwen3_next_offline_inference.py) |
| Qwen3.8-Flash-Next / Qwen4Exp | Supported | [implementation](./vllm_fl/models/qwen3_8_flash_next/) |
| Qwen3-4B | Supported | [example](./examples/offline_inference.py) |
| MiniCPM-o 4.5 | Supported | [example](./examples/minicpm/) |
| GLM-5 | Supported | [example](./examples/glm_5_offline_inference.py) |
| GLM-5.3 Flash | Supported | [implementation](./vllm_fl/models/glm5/model.py) |
| Qwen3.5-35B-A3B | Supported | [example](./examples/qwen3_5_offline_inference.py)  |
| BAAI/bge-m3 | Supported | [test](./tests/e2e_tests/serving/test_bge_m3.py) |
| MiniMax-M2.7 | Supported | [implementation](./examples/minimax_m27_offline_inference.py) |
| MiniMax-M3.1-Flash | Supported | [example](./examples/minimax_m31_offline_inference.py) / [deployment guide](./docs/minimax-m31.md) |
| HY4-Preview | Merging (NVIDIA); MetaX C550 validation pending | [NVIDIA installation](#hy4-on-nvidia) / [MetaX serve example](./examples/hy4_c550_serve.sh) |

### Supported Chips

| Chip Vendor | Status | Reference |
|-------------|--------|-----------|
| NVIDIA | Supported | - |
| Ascend | Supported | - |
| MetaX | Supported | - |
| T-Head | Supported | - |
| Iluvatar | Supported | - |
| Tsingmicro | Supported | - |
| Moore Threads | Supported | - |
| Hygon | Supported | - |
| Sunrise | Supported | - |
| ARM64 CPU | Supported | - |

## Quick Start

### Setup

1. Install vLLM

    For **NVIDIA** GPUs, install vLLM from the official [v0.24.0](https://github.com/vllm-project/vllm/tree/v0.24.0) release (optional if the correct version is already installed):
    ```sh
    pip install vllm==0.24.0
    ```

    For **non-NVIDIA** chips, install vLLM from source with the `empty` device target:
    ```sh
    git clone -b v0.24.0 https://github.com/vllm-project/vllm.git
    cd vllm
    VLLM_TARGET_DEVICE=empty pip install -v --no-build-isolation --no-deps .
    ```

2. Install vllm-plugin-FL

    2.1 Clone the repository:

    ```sh
    git clone --branch 0.3.1 https://github.com/flagos-ai/vllm-plugin-FL
    ```

    2.2 Install
    ```sh
    cd vllm-plugin-FL
    pip install --no-build-isolation .
    # or editable install
    pip install --no-build-isolation -e .
    ```

    Qwen3.8-Flash-Next / Qwen4 uses the HC, PLE and QSA operators available
    on [FlagGems-vllm main](https://github.com/flagos-ai/FlagGems-vllm).
    Follow the shared [FlagGems-vllm installation instructions](docs/flaggems-vllm.md).

    On devices without native FP8 support, run standard vLLM FP8 checkpoints
    with `--dtype bfloat16`. Qwen3.8-Flash-Next / Qwen4 converts supported
    per-tensor and block-scaled FP8 weights to BF16 when loading. ModelOpt,
    MXFP8, and compressed-tensors FP8 formats are not covered by this fallback.
    BF16 weights need about twice the device memory of FP8 weights; an FP8 KV
    cache request is likewise served as BF16 and may need twice the memory.

    For CUDA-like devices, including CUDA and HIP/ROCm environments that use
    PyTorch's CUDA dispatch key, build the plugin native extension by setting
    `VLLM_VENDOR=cuda` during installation:
    ```sh
    cd vllm-plugin-FL
    VLLM_VENDOR=cuda pip install --no-build-isolation .
    # or editable install
    VLLM_VENDOR=cuda pip install --no-build-isolation -e .
    ```

    This builds and installs `vllm_fl._C`, which provides native C++ support
    required by some graph/custom-op paths, especially when vLLM is installed
    with `VLLM_TARGET_DEVICE=empty`.

    If `VLLM_VENDOR` is not set, vllm-plugin-FL is installed as a Python-only
    plugin and the native extension is skipped.

3. Install [FlagGems](https://flagos-ai.github.io/FlagGems/getting-started/install/)

    3.1 Install Build Dependencies

    ```sh
    pip install -U scikit-build-core==0.11 pybind11 ninja cmake
    ```

    3.2 Install FlagGems

    ```sh
    git clone -b v5.3.4 https://github.com/flagos-ai/FlagGems
    cd FlagGems
    pip install --no-build-isolation .
    # or editable install
    pip install --no-build-isolation -e .
    ```

### Runtime compatibility hooks

The plugin installs runtime compatibility hooks through vLLM's plugin entry
points without modifying the installed vLLM package. Model-specific config and
model registrations are loaded only for their corresponding architectures.

Operator adapters use the plugin dispatch manager, so backend selection,
fallback, per-op policy, operator-list recording, and I/O diagnostics continue
to follow the common FlagOS controls.

On Iluvatar with vLLM 0.24, the FlagOS GPU runner binds all attention caches
within each decoder layer, including separate main and index caches. Binding
preserves layer order, cache order within a layer, tensor identity and shared
aliases. This cache initialization fix does not enable graph capture or establish
model or operator support; validate those separately in the target environment.

### Operator profiling

See the [operator profiling tools](./tools/operator_profile/README.md) for a
reproducible native-vLLM and plugin comparison workflow.

4. (Optional) Install [FlagCX](https://github.com/flagos-ai/FlagCX/blob/main/docs/getting_started.md#build-and-installation)

    4.1 Clone the repository:
    ```sh
    git clone -b v0.13.0 https://github.com/flagos-ai/FlagCX.git
    cd FlagCX
    git submodule update --init --recursive
    ```

    4.2 Build the library with different flags targeting to different platforms:
    ```sh
    make USE_NVIDIA=1
    ```

    4.3 Set environment
    ```sh
    export FLAGCX_PATH="$PWD"
    ```

    4.4 Installation FlagCX
    ```sh
    cd plugin/torch/
    FLAGCX_ADAPTOR=[xxx] pip install . --no-build-isolation
    # or editable install
    FLAGCX_ADAPTOR=[xxx] pip install -e . --no-build-isolation
    ```
    Note: [xxx] should be selected according to the current platform, e.g., nvidia, ascend, etc.


If there are multiple plugins in the current environment, you can specify use vllm-plugin-fl via VLLM_PLUGINS='fl'.

### Additional Steps for Ascend

1. Install [FlagTree](https://github.com/flagos-ai/flagtree/)

    ```sh
    RES="--index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple --trusted-host=https://resource.flagos.net"
    python3 -m pip install flagtree==0.6.1rc1+ascend3.5 $RES
    ```

    For other chips, please refer to [FlagTree](https://github.com/flagos-ai/flagtree/) for the corresponding version (e.g., `flagtree==0.6.1+iluvatar3.6`, `flagtree==0.6.1+metax3.6`, etc.).

2. Set required environment variable

    ```sh
    export TRITON_ALL_BLOCKS_PARALLEL=1
    ```

3. Select eager or full-decode graph execution

    For eager execution, add `enforce_eager=True` to the `LLM` constructor or
    pass `--enforce-eager` on the command line. For `FULL_DECODE_ONLY`, use:

    ```sh
    export VLLM_PLUGINS=fl
    export USE_FLAGGEMS=0

    vllm serve Qwen/Qwen3-0.6B \
        --dtype bfloat16 --tensor-parallel-size 1 \
        --max-model-len 2048 --max-num-batched-tokens 1024 --max-num-seqs 4 \
        --gpu-memory-utilization 0.3 \
        --no-enable-prefix-caching --no-async-scheduling \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4]}'
    ```

    This path uses the eager FX backend with NPU graph capture/replay. The
    standard Python-only FL installation above is sufficient. Use a compatible
    FlagGems/FlagTree installation when setting `USE_FLAGGEMS=1`.


### HY4 on MetaX C550

The [serve example](./examples/hy4_c550_serve.sh) targets two eight-card MetaX
C550 nodes with the MetaX vLLM 0.24.0 runtime, the HY4-Preview
`compressed-tensors` W8A8 checkpoint, BF16 activations and BF16 KV.
It uses eager execution, TP16, PP1, expert parallelism and RDMA collectives on
`inbond1`.
Install FL with the MetaX-specific FlagGems-vllm dependency. The pin includes
the public C550 BF16 sparse MLA provider from
[FlagGems-vllm #1364](https://github.com/flagos-ai/FlagGems-vllm/pull/1364).
Use a dedicated environment for this example so its operator version can be
installed alongside the matching MetaX vLLM runtime.

```bash
python -m pip install --no-build-isolation -e '.[hy4-metax]'
```

Run on both nodes with the same checkpoint and dependencies. Set
`NODE_RANK=0` on the head and `NODE_RANK=1` on the worker.

```bash
MODEL_DIR=/path/to/checkpoint NODE_RANK=0 NODE_IP="$LOCAL_IP" MASTER_ADDR="$HEAD_IP" \
    bash examples/hy4_c550_serve.sh
```

Collectives default to RDMA on `SOCKET_IFNAME=inbond1`. Set `NET_TRANSPORT=tcp`
to use TCP, or `SOCKET_IFNAME=auto` to leave the interface variables unset when
the runtime already provides them.

The example appends an INT8 linear exclusion using the existing dispatch
override for compatibility with the MetaX baseline's FlagGems scaled-matmul
contract. An explicit `VLLM_FL_FLAGOS_WHITELIST` takes precedence over the
append override.

Set `HY4_PROFILE=compact915` on both hosts to exercise the opt-in V1 framework
integration with TP8/PP2, a BF16 indexer and decode-only graphs. The
[compact915 guide](./docs/hy4-compact915.md) lists prerequisites, operator
coverage and the validation required for the published profile.

### HY4 on NVIDIA

HY4 is paired with this branch's vLLM 0.24.0 environment and the shared
[FlagGems-vllm integration](./docs/flaggems-vllm.md). Its MLA query concatenation
and graph-safe paged MQA logits APIs are now merged into upstream FlagGems-vllm.
The shared CI dependency now includes both APIs. Install the same pinned upstream
source using the integration instructions above; no separate HY4 upgrade is needed.

HY4 uses the public `flaggems_vllm` sparse indexer, cache and attention APIs;
query quantization uses general FlagGems. No model-specific dependency extra or
fork revision is required. The shared fused-operator rollout switch and its
default behavior are described in the integration documentation.
Runtime selection checks callable APIs, device kernels and the shared dispatch
policy before allocating model weights. A selected operator's execution error
propagates without retrying another implementation.

Use `hy4_safetensors` to load the preview checkpoint with expert slicing. The
portable path requires BF16 KV (`auto` with a BF16 model, or `bfloat16`); FP8 KV
requires the complete native sparse/cache/prefill path. Shared indexers require
pipeline parallel size 1. The [manual checkpoint smoke configuration](./tests/models/hy4/fp8_tp16.yaml)
requires 16 NVIDIA GPUs; the single-GPU dummy smoke checks model integration.
HY4-Preview currently targets NVIDIA H100, vLLM 0.24.0, the MXFP8 preview
checkpoint, BF16 activations and BF16 portable KV. Other chips, multimodal serving and portable FP8 KV
are not validated. Sparse indexer providers use explicit entry points while
preserving the real CUDA platform identity.
The portable sparse indexer checks the selected paged MQA logits provider's
graph capability before loading weights. Upstream FlagGems-vllm exposes
`fp8_fp4_paged_mqa_logits_graph` for static-grid CUDA Graph capture, reading
lengths and page mappings on the GPU on every replay. The shared dispatch
selects that public entry point when available; older operator builds without
the capability require `--enforce-eager`.

With the graph-safe operator build, use `FULL_DECODE_ONLY` with compilation
mode `NONE`, for example:

```bash
--compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4],"max_cudagraph_capture_size":4}'
```

The shared CachedOp prewarming from
[vllm-plugin-FL #552](https://github.com/flagos-ai/vllm-plugin-FL/pull/552) is
used after model loading. Whole-model Dynamo compilation remains limited
by the current FlagGems `libentry` implementation; CUDA Graph mode `NONE`
and eager execution remain available.

### Run a Task

#### Offline Batched Inference
With vLLM and vLLM-fl installed, you can start generating texts for list of input prompts (i.e. offline batch inferencing). See the example script: [offline_inference](./examples/offline_inference.py). Or use blow python script directly.
```python
from vllm import LLM, SamplingParams


if __name__ == "__main__":
    prompts = [
        "Hello, my name is",
    ]
    # Create a sampling params object.
    sampling_params = SamplingParams(max_tokens=10, temperature=0.0)
    # Create an LLM.
    llm = LLM(model="Qwen/Qwen3-4B", max_num_batched_tokens=16384, max_num_seqs=2048)
    # Generate texts from the prompts.
    outputs = llm.generate(prompts, sampling_params)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
```

## Advanced use

For dispatch environment variable usage, see [environment variables usage](./vllm_fl/dispatch/README.md#environment-variables).

### Using Cuda Communication library
If you want to use the original Cuda Communication, you can unset the following environment variables.
```sh
unset FLAGCX_PATH
```

### Using native CUDA operators
If you want to use the original CUDA operators, you can set the following environment variables.
```sh
export USE_FLAGGEMS=0
```
