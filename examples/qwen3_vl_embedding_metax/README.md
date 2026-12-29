# Qwen3-VL-Embedding-8B service preparation

Use the same public image as `container.sh` and `Dockerfile.native`:

```bash
IMAGE=harbor.baai.ac.cn/flagrelease-public/metax-plugin-0.32.0@sha256:1e73934aa791993ed5a67e1fc30eae952813ce4c27ef67b6d38abac574b53e1b
docker pull "$IMAGE"
```

The image includes PyTorch `2.10.0+metax3.9.0.8` and vLLM `0.32.0+empty`.
Keep the image's torch installation. The default service checks the complete
vendor build before loading weights. See `/work/runtime-archive.json` for the
actual versions. For the optional MetaX 3.8.1.0 comparison only, set
`E1_TORCH_VERSION=2.10.0+metax3.8.1.0` inside that container before running
`serve.sh`. Report the two builds separately.

Follow the [C550 setup](../../docs/usage/qwen3_vl_embedding_metax.md) to start
the archive service. Wait for HTTP 200 from `/health`. In a second shell in
the same container, choose one starting condition for each fresh run.

- **Cold service** — Run `bench` immediately. The first requests include any
  remaining compilation and tuning costs.
- **Prepared service** — Run `prepare` once and then `bench` in the same
  container. Use this for a warmed service without collecting traces.
- **Coverage and throughput** — Run `profile` and then `bench`. The trace
  requests already exercise the service. Skip `prepare` for this case.

For a prepared service, run the following from the checkout to measure
only 1K and 4K. Each command selects its own lengths.

```bash
set -e
APP=examples/qwen3_vl_embedding_metax
bash "$APP/evaluate.sh" prepare --lengths 1024 4096
cat /work/results/startup-preparation/summary.json
bash "$APP/evaluate.sh" bench --lengths 1024 4096
cat /work/results/bench/summary.json
```

Preparation replays the two verified text input sets for each length at
concurrency eight. The `warmup` and `profiled` names identify the input sets
of 8 and 16 requests. Preparation never starts the profiler. The example
prepares 48 requests and then times 2048 requests, 1024 per length at
concurrency eight. The benchmark always uses zero additional warmups and
keeps all timed samples. It checks the original token counts, input length
digests, timing and throughput thresholds.

Omit `--lengths` on **both** commands for 1024, 4096 and 16384 tokens
(72 preparation requests and 3072 measured requests). Each selected length
runs once, in the order given. The `profile`, `retrieval` and `review`
actions do not accept `--lengths`. Collect all three trace windows for
coverage review.

Report the starting condition and selected lengths with the benchmark.
For prepared runs include `elapsed_s` and `completed` from the preparation
summary. Total time includes request generation and checks. Per-set
`seconds` measures replay time. Each set has a separate receipt file and
input and receipt SHA-256 digests. A failed or interrupted preparation
does not produce a complete summary. Start with a fresh service and output
directory for another run.
