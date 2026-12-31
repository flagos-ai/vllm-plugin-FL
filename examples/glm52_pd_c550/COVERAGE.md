# GLM-5.2 operator coverage on MetaX C550

Run from `examples/glm52_pd_c550` on four assigned eight-card hosts.
Use the same checkpoint, placement, network and driver for both deployments.
Collect the two deployments in sequence. Each needs a fresh run ID and
exclusive access to the service. Restrict the model, transfer and profiling
ports to the test hosts. Use a writable data volume. The raw decode trace
alone can exceed 10 GB. Keep additional space for the environment, compiler
cache, trace index and evidence. Work under the account authorized to read
the Docker outputs.

| Setting | Both deployments |
| --- | --- |
| Model | W8A8, BF16 main KV, FP8 indexer keys, 64-token cache blocks |
| Placement | Two TP16 engines, PP1, P0/P1 for prefill and D0/D1 for decode |
| Short limits | 25 prefill sequences, 32 decode sequences, KV budgets 7500000000 and 15200000000 bytes, GPU memory utilization 0.93 |
| Graphs | FULL_DECODE_ONLY, P sizes 1/14/25, D sizes 1/14/32 |
| Batch | 64 concurrent requests, 4096 input tokens, 1024 output tokens, temperature 0, ignore EOS, prefix caching disabled |
| Window | Two 8-token probes, a 64-request warm-up, then 64 recorded requests. Capture global rank 0 of each engine. |

The 4K workload uses the actual short serving scenario. The SHA-256 of the
64 recorded prompt arrays serialized with Python `json.dumps` is
`5da29846e4eb0fb316e41edf73c9a30a358dc50142e5075ee92a35a8ec7626a9`.
These requests test operator coverage. Keep them out of throughput and
quality results. Never use a running evaluation, an earlier benchmark
deployment or an engine that already processed additional requests.

## 1. Plugin deployment

Follow [Prepare the release](README.md#prepare-the-release) and
[Start and check](README.md#start-and-check) with `PROFILE=short` and a
fresh `RUN_ID`. Preserve the host shell variables on all four machines.
Stop after the two probes and `verify --requests 2` on all four.
Only **P0** runs the next command, once.

```bash
set -euo pipefail
bash coverage.sh flagos capture
```

When both profile stops have returned, run on **each host**.

```bash
bash coverage.sh flagos collect
```

Require 130 complete handoffs per TP worker. Collection saves worker
receipts and the generated-source cache before the containers exit.
After **all four** collections succeed, run on **each host**.

```bash
bash container.sh stop
bash coverage.sh flagos export
```

Keep the plugin run ID and the four review directories printed by the
exporter. Extraction is CPU-only and can continue after release of the GPUs.

## 2. Independent vendor deployment

Use the same four role assignments, verified weights, IP and RDMA settings.
The control uses the public MetaX vLLM 0.32 runtime, MCCL and Mooncake.
The plugin uses the vLLM 0.24 runtime and FlagCX. Record both software
environments. Compare functional coverage only. Keep the same model, indexer
precision, execution parameters and request set. The control uses
`vllm-metax` at [0962c873](https://github.com/MetaX-MACA/vLLM-metax/tree/0962c8735ffe4795800030680311410848512b82).
[The installer](native.sh) verifies upstream hashes and places the vendor
`mcoplib` 0.4.15 wheel before 0.4.14 on the import path. On C550, 0.4.14
issued FP8 cache kernels but left the tested destinations unchanged.
The image already includes the RDMA libraries. Make the Mooncake bootstrap
port 28998 and RDMA peers available within the isolated test network.

On **each host** use a new run ID shared by all hosts. The example expects
that device 0 is assigned and idle. Choose the correct physical number.
`prepare` copies the base Python environment into a new directory and
installs there. It needs access to GitHub, the MetaX wheel repository and
a PyPI index. Set `NATIVE_INDEX` to the HTTPS mirror used on your network
if necessary. The image and scripts are pinned by
[Dockerfile.native](Dockerfile.native) and [native.sh](native.sh).

```bash
set -euo pipefail
export PROFILE=short RUN_ID=glm52-native-r1
export NATIVE_HOME="$OUT/$RUN_ID-vendor"
mkdir -p "$OUT"
image=$(bash native_container.sh image)
docker image inspect "$image" >/dev/null 2>&1 || docker pull "$image"
bash native_container.sh prepare
mx-smi
bash native_container.sh check 0
```

Require `cache_and_import_checks_passed`, `status=passed` in the indexer
output and `status=moe_passed` for the synthetic expert check. The checks
verify FP8 bytes, scales and guard pages, changed inputs on graph replay,
paged reads, prefill and decode scores, and TopK sets. They use one device
and no model weights. Never continue with missing writes, a different
indexer dtype or failed checks.

The pinned vLLM binding passes an optional eighth scatter argument to
`moe_align_block_size`. The native mcoplib 0.4.15 kernel takes seven
arguments. [The control worker](native_worker.py) installs a
[process-local adapter](native_moe.py) before loading weights. It checks
the library, upstream binding and schema, forwards the original seven
arguments and rejects a requested scatter output. The underlying vendor
kernel and expert math stay unchanged. Every native receipt records the
adapter. The plugin deployment does not import it.

For W8A8, the check uses a single TP16 shard with 256 experts and eight
routes per token. It exercises shapes [256, 256, 6144] and [256, 6144, 128]
on 1, 14, 32 and 128 synthetic rows. The input and intermediate values
have uniform nonzero magnitudes per quantization row, allowing a closed-form
CPU reference. Check BF16 output within 1% relative tolerance and require
bitwise equality between eager execution and graph replay at 1, 14 and 32
rows, including after changing the input and route IDs. This is an
operator diagnostic only.

On **each host**, with all eight cards assigned and idle, run the following.
The worker commands start in the background. Start both members of each
engine before waiting for readiness.

```bash
bash native_container.sh create
bash native_container.sh worker
```

Run `ready` on **P0 first**. It waits up to 2700 seconds for the prefill
and decode health endpoints. Then run the same check on P1, D0 and D1.
The two leaders must report at least 79040 and 163840 KV tokens respectively.

```bash
bash native_container.sh ready
```

Only **P0** runs the following once. The native client contacts ports
9841 and 9842 directly. It includes both probes. Skip the plugin router,
arm and standalone probe commands on this deployment.

```bash
bash coverage.sh native capture
```

Check the captured P/D pairs and engine token sources with
[capture_native.py](capture_native.py). The registry must contain all 16
producer ranks. The 130 unique transfers are verified per engine. Native
worker receipts independently verify the 32 processes, loaded software,
indexer cache and profile boundaries. Run on **each host**.

```bash
bash coverage.sh native collect
```

After all four collections complete, run on **each host**.

```bash
bash native_container.sh stop
bash coverage.sh native export
```

## 3. Review the two captures

For each host the exporter prints `$OUT/$RUN_ID/$ROLE/review/ARM`. Copy
the **contents** into a new, private review directory under the matching
arm. Keep the original role logs, complete traces, compiler artifacts and
launch records until review is complete. The smaller review tree should
look like this.

```text
case/
  native/   coverage/  p0/  p1/  d0/  d1/  P/  D/
  flagos/   coverage/  p0/  p1/  d0/  d1/  P/  D/
  proof/
```

Here `P` and `D` contain [extracted rank-zero evidence](extract_trace.py)
from P0 and D0. The lower-case names contain per-host worker summaries.
`coverage` comes from P0. Confirm 64 successful measured completions per
engine, 262144 input tokens, 65536 generated decode tokens, zero preemptions,
the same external and local token counts, and one profiling interval.
Check the separate worker and engine receipts. Never combine partial runs.

On the review machine, from the same checkout, replace `CASE` with the
directory above. The following commands generate a draft and a blank
mapping from the four measured traces.

```bash
set -euo pipefail
export CASE=/var/tmp/glm52-review/case
mkdir -p "$CASE/proof"
for arm in native flagos; do
    python3 -B review_coverage.py draft --root "$CASE" --arm "$arm" \
        --out "$CASE/$arm/deployment.json"
done
python3 -B review_coverage.py inventory --root "$CASE" --out "$CASE/review.csv"
```

Check every deployment field against the actual logs. Fill in `run`,
`driver` and `proof` in each JSON. Use a file path relative to `case/proof`
for each evidence reference. Include the commit, installed software,
checkpoint verification, device placement, launch arguments and capture
boundaries in the deployment evidence. Set `reviewed` to `true` only after
checking the recorded conditions. A differing condition requires a new
matched window.

Keep all original inventory fields. Review **every** group in
`review.csv` against `evidence.csv.gz` and enter the following columns.
Treat kernel names as text when opening the CSV.

| Field | Review rule |
| --- | --- |
| `type`, `identity` | Use the same operator type and normalized functional identity on both sides. Share an identity across P and D only for the same function. |
| `implementation` | Use `native` for vendor groups. For the plugin, use `FlagGems`, `FlagGems-vllm`, `FlagTree` or `FlagCX` only for a proven replacement. Mark vendor work `fallback`. Use `extra` with identity `-` for verified plugin-only work. Use `unknown` for unresolved evidence. |
| `basis`, `proof` | Explain normalization, graph association, call site and implementation. Reference a local evidence file under `case/proof`. Include event IDs and exact source or JIT locations. |

`kernel_sources.json` lists candidates only. Verify the executing kernel,
call site, graph bucket and fallback branches. For eager reference,
match full signatures including templates within the same environment
and stage. Preserve ambiguous candidates and original event totals.
For a fusion, repeat its unchanged plugin row once per proven original
identity with distinct mapping evidence. The same identity counts once
across stages. Run the final check with the reviewed file.

```bash
python3 -B review_coverage.py compare --root "$CASE" --review "$CASE/review.csv" \
    --out "$CASE/result.json"
```

The denominator is the union of native P and D identities. A full hit
requires a proven replacement at every native stage and no fallback.
The gate uses exact integers, `5 * numerator >= 4 * denominator`.
Unresolved evidence keeps the review pending. Inspect the per-function
mapping, unmatched groups, proof digests and output status before
reporting a result. The tool checks consistency. Responsibility for
the source attribution and correctness of each proof remains with the reviewer.

If a capture fails, keep the logs and stop only its named containers.
Use a fresh run ID for the next attempt. Reuse a verified native
installation by keeping `NATIVE_HOME` unchanged and skipping `prepare`.
Do not replay individual requests or reuse a partial output directory.
