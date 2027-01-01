# Qwen3-VL-Embedding-8B text pooling on one MetaX C550

Use the [MetaX environment](metax.md) for vLLM 0.32.0 with FlagTree,
FlagGems and this plugin checkout installed. Supply a local official model
directory with configuration, tokenizer, template and BF16 weights. No
checkpoint or evaluation corpus is included.

## Install the checkout inside the release image

Use the pinned image below for the E1 throughput reference. It provides
PyTorch `2.10.0+metax3.9.0.8` and vLLM `0.32.0+empty`. The service checks
the vendor build and records it in `/work/runtime-archive.json`.

On the Linux host choose an assigned idle C550 and a free TCP port. Mount
a complete checkpoint, including any files referenced by symlinks.

```bash
MODEL_PATH=/data/models/Qwen3-VL-Embedding-8B
IMAGE=harbor.baai.ac.cn/flagrelease-public/metax-plugin-0.32.0@sha256:1e73934aa791993ed5a67e1fc30eae952813ce4c27ef67b6d38abac574b53e1b
docker run --rm -it --init --name qwen-e1 --network host --shm-size 16g \
  --device /dev/mxcd --device /dev/dri -e GPU=0 -e PORT=18971 \
  --mount "type=bind,src=$MODEL_PATH,dst=/model,readonly" \
  -w /src --entrypoint /bin/bash "$IMAGE"
```

Inside the container fetch the reviewed PR, then install and start it.

```bash
export PATH=/opt/conda/bin:/flagos/bin:$PATH
git init -q /src/qwen
cd /src/qwen
git fetch --depth=1 https://github.com/flagos-ai/vllm-plugin-FL.git refs/pull/997/head
git checkout --detach FETCH_HEAD
git rev-parse HEAD
APP=examples/qwen3_vl_embedding_metax
bash "$APP/install.sh"
bash "$APP/serve.sh"
```

The installer builds the plugin without changing the image's hardware
stack and installs its hash-pinned Transformers wheel alongside it. For
offline installation mount a directory containing that wheel at `/wheels`.
No plugin bind mount is used. Check `http://127.0.0.1:18971/health` on the
host. The archive preset keeps the measured processor budgets, while all
evaluation inputs are text.

For a throughput check without the profiler, use a second shell in the
same container at the repository root. Keep service preparation separate
from the timed samples. See the [benchmark guide](../../examples/qwen3_vl_embedding_metax/README.md)
for cold starts and the full three-length test.

```bash
export PATH=/opt/conda/bin:/flagos/bin:$PATH
cd /src/qwen
APP=examples/qwen3_vl_embedding_metax
bash "$APP/evaluate.sh" prepare --lengths 1024 4096
cat /work/results/startup-preparation/summary.json
bash "$APP/evaluate.sh" bench --lengths 1024 4096
cat /work/results/bench/summary.json
```

For coverage, collect the separate native reference and start a fresh FL
service with `bash "$APP/serve.sh" coverage`. Follow the
[paired profile and review steps](../../examples/qwen3_vl_embedding_metax/README.md#slot-mapping-and-coverage-review).
For combined runs, follow FL profiling with `bash "$APP/evaluate.sh" bench`. To test
retrieval instead, stop the service with Ctrl+C, run
`python3 "$APP/prepare.py" retrieval /mteb` and
`bash "$APP/serve.sh" retrieval` in the first shell and run
`bash examples/qwen3_vl_embedding_metax/evaluate.sh retrieval` in the
second shell. Copy results from `/work` before exiting the container.
The host-side `container.sh` launcher remains available.

## Serve and query with the text-only preset

Run inside the prepared runtime from the repository root. Choose an idle
device and an unused port. Add `--dry-run` to inspect the CLI without loading
the model.

```bash
MODEL_DIR=/path/to/Qwen3-VL-Embedding-8B GPU=0 PORT=8000 \
  bash examples/qwen3_vl_embedding_metax/launch.sh
```

After the health check returns HTTP 200, send a text-only request.

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8000/health
curl --noproxy '*' -fsS http://127.0.0.1:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-VL-Embedding-8B","messages":[{"role":"user","content":[{"type":"text","text":"Example text"}]}],"encoding_format":"float","add_special_tokens":true,"add_generation_prompt":true}' \
  | python3 -c 'import json, math, sys
r = json.load(sys.stdin)
v = r["data"][0]["embedding"]
assert len(v) == 4096 and all(map(math.isfinite, v))
assert abs(math.hypot(*v) - 1) < 0.015
print(len(v), r["usage"]["prompt_tokens"])'
```

## Profile and fallback

The launcher sets `VLLM_FL_QWEN3_VL_EMBEDDING_E1=1` in the serving process.
It selects BF16, TP1, the V1 pooling runner and the embed converter. Text
prompts may span multiple 2048-token scheduler steps. The maximum context
is 73728 tokens including the template. The 51 piecewise graph sizes end
at 512. Prefix caching and image/video input are disabled.

Worker initialization registers model operators before construction and
defers the lightweight ATen allowlist until the checkpoint loader exits
successfully. Matrix multiplications remain outside the allowlist. One
Triton program reads a token's eight key and value heads and stores 128
elements per head into each half of a packed 256-element destination.
Only slot-map rows are written. Negative slots and out-of-range pages are
skipped. The scheduler must supply unique valid nonnegative slots.

Other dtypes, cache strides, storage relationships, quantized modes or slot
formats retain the backend's original writer selection. Unset the profile
and use the regular MetaX launch configuration for other models or runners.

## Validation

```bash
python3 -B tests/unit_tests/worker/test_qwen3_vl_embedding_metax.py -v
RUN_C550_TESTS=1 python3 -B tests/unit_tests/worker/test_qwen3_vl_embedding_metax.py -v
```

The first command runs isolated CPU contracts and skips device execution.
The second also checks an interleaved allocation including guard pages on
a C550. Before using this profile for performance comparisons, repeat the
service smoke test, compare vectors with the default backend for identical
inputs and verify chunked 1K, 4K and 16K requests at concurrency eight.
Record actual prompt tokens per second, mean and P99 end-to-end latency
and retrieval nDCG@10 for SciFact and ArguAna. This port still needs
hardware validation, including graph replay with changed slot maps.
