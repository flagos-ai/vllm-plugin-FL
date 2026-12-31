# GLM-5.2 W8A8 with disaggregated prefill and decode on MetaX C550

Run a single public OpenAI-compatible endpoint on P0. P0/P1 form the prefill
engine and D0/D1 form the decode engine. Each host contributes eight C550
devices. Workers use multiprocessing, MCCL within each engine and FlagCX for
cross-engine KV transfer. The example is isolated from the default plugin.

## Prerequisites

- Four dedicated Linux x86-64 hosts, each with 8 × 64 GiB C550 devices, a
  compatible host driver, Docker, Bash, Git, curl, Python 3.10+, iproute2,
  and a working RDMA fabric. The reference hosts had 1 TiB RAM each.
- Use an isolated, trusted network. The HTTP and distributed process ports have
  no built-in authentication. Allow inter-worker traffic, including the
  rendezvous ports 23731/23732, the 8998 bootstrap range and dynamically
  allocated peer ports. Keep 9841 and 9842 internal. Restrict 9840 to clients.
- Supply an authorized `GLM-5.2-W8A8-INT8` checkpoint, one readable copy
  per host. All paths given to the host scripts must be absolute. The
  [manifest](checkpoint.json) describes 282 weight shards and seven metadata
  files. A BF16 or FP8 checkpoint is incompatible. No weights, evaluation
  prompts or generated answers are distributed here.
- Set all four addresses on **every** host, using the same order. Select
  one local role per host. Replace the documentation addresses below.

## Prepare the release

Start at the root of this PR checkout. Fetch four pinned inputs once and copy
the checkout and the resulting `sources` directory to the other three hosts
if those hosts cannot reach GitHub. Use a new directory for the fetch.

```bash
cd examples/glm52_pd_c550
bash sources.sh fetch "$PWD/sources"
```

The GLM installer extracts the pinned FlagTree 0.5.1 toolchain into the
container's private library directory. vLLM 0.24 imports MiniMax M3 during
generic kernel warm-up, including on GLM workers. Its decorators pass
`do_not_specialize_on_alignment`. [The compatibility patch](patches/glm52-flagtree.patch)
matches the reference JIT signature. The keyword is accepted as a no-op on
this toolchain. The installer checks both source digests and tests decorator
construction before loading weights. The underlying compiler, GLM kernels
and other installations are unchanged.

On each worker, from the same example directory, configure one shell for the
entire run. Use a unique run ID for every deployment and a fresh log directory.

```bash
export P0_IP=192.0.2.1 P1_IP=192.0.2.2 D0_IP=192.0.2.3 D1_IP=192.0.2.4
export ROLE=p0 PROFILE=short RUN_ID=glm52-r1
export WEIGHTS=/models/GLM-5.2-W8A8-INT8 OUT=/var/tmp/glm52-results
export SOURCES="$PWD/sources" PD_IFACE=inbond1 PD_GID=3
docker pull "$(bash container.sh image)"
python3 -B checkpoint.py "$WEIGHTS" --full
bash container.sh create
bash container.sh install
```

Change `ROLE` to `p1`, `d0` and `d1` on the remaining hosts. Full SHA-256
verification reads every byte once per new checkpoint. The create step
automatically checks the metadata hashes and each shard size on every start.

With four active ports named in order 0 through 3, P uses all four and D
uses port 1 for MCCL. P0 and D0 use port 2 for local ranks 0–3 and port 1
for ranks 4–7 for FlagCX. For different hardware naming or topology, set
`PD_HCA` to a comma-separated local device list for MCCL and set
`PD_KV_LOW` and `PD_KV_HIGH` to the two local RDMA device names for FlagCX
before `create`. Verify the GID matching your subnet. The script validates
the local IPv4 address and active devices. P1 and D1 leave FlagCX selection
at its default.

The image name refers to its publisher's original workload. It provides the
MACA 3.7 SDK, PyTorch 2.8, vLLM 0.24 and a bundled MetaX 3.0 compiler archive.
[install.sh](install.sh) verifies and extracts that archive into the
container's isolated runtime, builds the pinned FlagGems and plugin wheels
and compiles FlagCX with the interservice P2P API. It needs no network.
[check_install.py](check_install.py) checks the import paths, package versions,
plugin file contents and P2P symbols. The launch process removes image-specific
model flags. The installation leaves the host Python environment untouched.

The installer checks the six files in the [native dependency manifest](native_dependencies.json)
on every host. Only short-profile decode hosts build the extension. The public
image has MCTlass and the routed W2 operator but lacks GLM's W13 SwiGLU
module. [build.py](swiglu/build.py) checks the SDK header digest and builds
[w13.cu](swiglu/w13.cu) with a private copy of the epilogue. This preserves
BF16 rounding of both projections before activation. Nothing is written to
the SDK. Installation fails if either module is missing.

Optionally, after installation and **before** launching workers, run this on
D0. It tests layer 3 expert weights with two deterministic inputs at both
14 and 32 rows. Check the four JSON records for replay equality, hashes and
the count of differences from the independent calculation.

```bash
docker exec -w /glm -e PYTHONPATH=/opt/glm52/runtime/lib \
  -e MACA_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES=0 "glm52-$RUN_ID-d0" \
  /opt/conda/bin/python -B swiglu/verify.py /models/GLM-5.2-W8A8-INT8
```

## Start and check

1. On **all four hosts**, run `bash container.sh worker` within the same
   launch window. Each command returns after starting a background process.
   Follow `$OUT/$RUN_ID/$ROLE/logs/$ROLE.log`.
2. On **P0**, run `bash container.sh wait`. It checks both backend health
   endpoints and times out after 1800 seconds by default.
3. On **D0 and D1**, run `bash container.sh arm` to mark the start of
   diagnostic traffic in the reduction logs.
4. On **P0**, run the following commands once.

```bash
bash container.sh router
bash container.sh probe
```

The probe sends two concurrent 4096-token prompts, verifies both 8-token
streamed completions and checks that at least 8190 tokens came from remote
KV with at most two locally computed prompt tokens at D. Then on **each
host** run `bash container.sh verify --requests 2`. This checks eight local
rank counters, native exponential sampling and the absence of a KV failure
marker. The short profile also checks parallel/serial manifest equality.
On D0 and D1, it requires both 14- and 32-row routed W2 execution markers
on every rank. Those markers are emitted only after successful interleaved
W13 execution. A missing marker invalidates the measurement.
Do not send other requests between this check and the benchmark.

## Operator coverage

For an independent 4K comparison follow the [operator coverage procedure](COVERAGE.md).
Use two fresh short deployments. The native control uses a standalone
MetaX installation. The plugin uses the same runtime as the short benchmark.
Keep the measured window separate from evaluation and throughput runs.

## Measure throughput

Use the client in the P0 container, targeting the router's `/v1/completions`
endpoint. The default short run covers 1024 and 4096 input tokens in that order.

```bash
bash container.sh bench --lengths 1024 4096
```

Each length gets one separately saved warm-up and three measured rounds.
Each round contains 64 requests, concurrency 64, with exactly 1024 generated
tokens each. The script checks counts, failures and both throughput calculations
from wall time. Round 0 is excluded. Each metric is the median of its own three
values. Read `$OUT/$RUN_ID/p0/logs/{1024,4096}-median.json`. The five columns
are total tok/s, Mean TTFT (ms), P99 TTFT (ms), Mean TPOT (ms), output toks/s.
[benchmark.py](benchmark.py) records both unrounded gates, computed from the
corresponding H100 references divided by 3.4 and multiplied by 0.8.

Run `bash container.sh verify --requests 514` on **every host** after the
short run (2 probes + 2 lengths × 4 rounds × 64 requests). A single length
requires 258. Each worker must report the expected count on every local rank.
A probe is sent once per new deployment. Existing benchmark files are
protected against overwrite.

| Profile | Input tokens | Parallelism per engine | P / D max sequences | Router P / D token budget |
| --- | ---: | --- | ---: | ---: |
| short | 1024, 4096 | TP16 | 25 / 32 | 79040 / 163840 |
| mid | 16384 | TP16 | 25 / 10 | 79040 / 174080 |
| long | 65536 | TP8 × PP2 | 2 / 3 | 131200 / 199680 |

Use a fresh deployment for each profile and select `bash container.sh bench`
without length arguments for its default lengths. The long profile pairs
pipeline stages across P and D. For a clean stop, call `bash container.sh stop`
on every host, beginning with P0. The script checks the saved ID and run label
before operating on a container. Host results remain in `$OUT/$RUN_ID`.

## Accuracy

Use a separate `mid` service. On P0, after the same probe and verification,
use the pinned FlagEval image with authorized offline GPQA Diamond and MATH-500
data. Set a new private result directory for each invocation.

```bash
export EVAL_DIR="$OUT/$RUN_ID/evaluation"
bash evaluate.sh run
```

`prepare` instead of `run` performs offline protocol verification only.
Both modes reopen all 698 private request files under the host account and
verify both task digests before contacting the model. The offline evaluator
keeps its dataset cache private. Use a fresh directory owned by the caller
on a filesystem supporting hard links and the Docker user mapping.
The generation client checks prompt lengths, uses a maximum concurrency
of two, temperature 0.9, top_p 1.0, top_k -1, seed 1234 and up to 64000
generated tokens in a context of 67584. It writes one receipt per document.
Scoring is offline. It checks the original request set, sample counts,
outputs, usage and aggregated scores. Blank final answers receive zero.
The primary gates are 171/198 strict matches and 457/500 exact matches.
Read `scores/<task>/verified.json` under the evaluation directory.
Treat requests, responses and detailed reports as restricted data.

## Source map and offline tests

- [sources.sh](sources.sh) pins the 0.24-compatible plugin, FlagGems, FlagCX
  and the nlohmann/json header. The adapter uses a pinned historical plugin
  API because the main branch targets a different runtime.
- [assemble.py](assemble.py) creates a new plugin source tree. [overlay](overlay)
  adds modules. [patches](patches) contains the shared delta, TP16 P/D
  differences, mid-profile refinements and the paired PP2 alternative.
  [profiles/long](profiles/long) contains the PP2 decode specialization.
- [launch.py](launch.py) owns role parameters and runtime flags.
  [pd/router.py](pd/router.py) forwards requests and
  [pd/pipeline_cohort.py](pd/pipeline_cohort.py) manages reservation lifetimes.
- Run `python3 -B test_profile.py` without GPUs. In the release container
  run `cd /glm && /opt/conda/bin/python -B test_admission.py` for admission,
  cancellation, invalid request and fragmented stream tests.
- If a worker fails, inspect its install log and role log before retrying.
  Confirm that the device interface, GID, addresses and run ID are correct.
  Stop all four containers and choose a new run ID if any worker is replaced.
  Never combine results from different profiles or deployments.
