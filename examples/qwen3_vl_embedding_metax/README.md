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
- **Coverage** — Collect native and FL traces separately as described below.
  For a combined run, follow `profile` with `bench` on FL and skip `prepare`.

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

## Slot mapping and coverage review

Collect the independent MetaX reference first. From this directory on the
host, set `MODEL_DIR` to the checkpoint and select a free GPU. In separate
terminals run the following steps in order. For each service, wait for a
successful health check and use its printed container ID in terminal B.

```bash
# Terminal A
docker build --pull -t qwen-e1-native -f Dockerfile.native .
MODEL_DIR="$MODEL_DIR" GPU=0 PORT=8000 bash container.sh native
# Terminal B
curl --noproxy '*' -fsS http://127.0.0.1:8000/health
docker exec "$CONTAINER" bash /example/evaluate.sh profile
# Terminal A: stop the native service with Ctrl+C before switching
MODEL_DIR="$MODEL_DIR" GPU=0 PORT=8000 bash container.sh coverage
# Terminal B: update CONTAINER to the FL container ID
curl --noproxy '*' -fsS http://127.0.0.1:8000/health
docker exec "$CONTAINER" bash /example/evaluate.sh profile
```

For an in-container installation the equivalent FL command is
`bash "$APP/serve.sh" coverage` followed by `bash "$APP/evaluate.sh" profile`
in another shell. Use a fresh output directory. The regular archive and
retrieval services do not install the slot observer.

Set `FL_RUN` and `NATIVE_RUN` to the two printed run directories. On the host
with Python 3.11+ run the checks below. No benchmark is needed.

```bash
python3 evaluate.py slots --run "$FL_RUN" --native "$NATIVE_RUN" > "$FL_RUN/slots.json"
# Inspect the traces and fill in "$FL_RUN/results/profile/review.csv".
python3 evaluate.py review --run "$FL_RUN" --native "$NATIVE_RUN"
```

Both sides use 8 warmup and 16 profiled requests per length. The checks
compare ordered request digests for all three windows. For ID 20, inspect
`slot-mapping/<length>.json` and the corresponding entries in `slots.json`.
Each FL launch checks the live function handle, loaded binary and FlagTree
wheel provenance. Its CPU annotation must contain one launch on the same
thread linked by correlation ID to a device kernel with a matching grid.
Handles in receipts are process-local ordinals. Generic kernel names alone
are insufficient. The native trace supplies the reference, not FL evidence.

The verifier never fills the review sheet. Supply a decision and evidence
for every ID and length where applicable. Only mark a hit if all applicable
windows agree. A verified slot binding does not establish other operators'
coverage. Review rechecks slot evidence before accepting an ID 20 hit.
