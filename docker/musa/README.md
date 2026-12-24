# MUSA CI image (vLLM 0.24)

The MUSA CI image for the vLLM 0.24 line wraps the FlagOS-packaged Moore
Threads stack:

```text
harbor.baai.ac.cn/plugin/musa-ph1.4.3.5-tree0.6.1a2-triton3.6.0-cxnone-plugin0.3.0-vllm0.24.0-cp310-pt290-x64@sha256:6f7c2209c76166c4033bf7693bf5164ed6aee96c1020307b1bd358993c69ac87
```

The base provides MUSA 4.3.5, torch 2.9.0 + torch_musa 2.9.0, vLLM 0.24.0
(empty-device build), and FlagGems 5.3.2.post1.dev22 (`b1f939eb5`). `Dockerfile`
installs `flagtree==0.6.1a2+mthreads3.6` (Triton 3.6.0) by default after removing
conflicting compiler distributions, replaces the base's plugin with the
repository's `vllm-plugin-fl` package, adds build
tooling and CI test dependencies, and fails the build if the base does not
carry the expected vendor stack. The resulting dev, CI, and release images
work without mounting a source checkout. The v0.20.2 image that wrapped Moore
Threads' own registry image directly is kept as `Dockerfile.v0.20.2`.

## Attention backend

When FL dispatch selects `vendor:musa` for dense attention, automatic selection
and `--attention-backend FLASH_ATTN` try the optional `vllm-musa` FlashAttention
backend. Its variable-length kernel must be available and its validator must
accept the request, including any explicit KV block size. Otherwise FL keeps
Triton. Use `--attention-backend TRITON_ATTN` to skip the probe. MLA, sparse
attention and other dispatch providers keep their existing behavior.

Keep `VLLM_PLUGINS=fl` when both plugins are installed. The FL dispatch log
shows the selected class. No additional dependency is required for Triton.

## Optional full decode graphs

FL normally downgrades full graph modes to `PIECEWISE` on MUSA because some
runtime and collective library versions cannot capture all decode operations.
On a stack with compatible stream capture and tensor-parallel communication,
you can preserve an explicit `FULL_DECODE_ONLY` request. For example:

```bash
VLLM_PLUGINS=fl VLLM_FL_ALLOW_FULL_CUDAGRAPH=1 \
  vllm serve "$MODEL" --tensor-parallel-size 2 \
  --compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY"}'
```

This keeps torch.compile disabled and replays captured graphs for decode.
All attention groups must resolve to `MUSAFlashAttentionBackend`. Triton
produced repeated, invalid tokens during full decode replay on MTT S5000.
If FL selects Triton or another backend, startup stops before capture.
The flag leaves `FULL`, `FULL_AND_PIECEWISE`, `PIECEWISE` and eager execution unchanged.
Validate capture and output accuracy on your stack before deployment.
If capture fails, unset the variable and restart with your previous settings.

## Build and push

From the repository root:

```bash
IMAGE_TAG="v0.24.0-musa-ci-$(git rev-parse --short HEAD)"
docker/build.sh --platform musa --target ci --image-tag "$IMAGE_TAG" \
  --image-name harbor.baai.ac.cn/plugin/vllm-plugin-fl

docker push "harbor.baai.ac.cn/plugin/vllm-plugin-fl:$IMAGE_TAG"
```

`.github/configs/musa.yml` pins the published CI image by tag and digest. The
MUSA platform is enabled in `.github/configs/platforms.yml`.

## Validate on a MUSA host before enabling CI

```bash
# 1. Hardware check (mthreads-gmi must be on PATH inside the container).
bash .github/scripts/musa/check.sh

# 2. Verify the preinstalled plugin and stack imports. In CI, setup.sh also
#    installs the checkout editable so pull-request changes override it.
GEMS_VENDOR=mthreads VLLM_PLUGINS=fl MTHREADS_VISIBLE_DEVICES=all \
  bash .github/scripts/musa/setup.sh

# 3. Run the same suites CI would run.
python tests/run.py --platform musa --scope unit
python tests/run.py --platform musa --scope functional
python tests/run.py --platform musa --scope e2e
```

E2E cases (`tests/platforms/musa.yaml`, device `s5000`) expect model files
under `/data/models/` (e.g. the Qwen3.6 cases used by the 0.24 line).

## Switching the vendor stack

When Moore Threads publishes a refreshed stack, rebuild without touching the
Dockerfile:

```bash
MUSA_BASE_IMAGE=harbor.baai.ac.cn/<project>/<new-stack-image>:<tag> \
  docker/build.sh --platform musa --target ci --image-tag v0.24.0-musa-ci
```
