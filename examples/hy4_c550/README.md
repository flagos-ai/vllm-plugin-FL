# HY4 Final in the C550 base container

Use the public base image pinned by digest in the adjacent Dockerfile.
On each of two hosts reserve eight idle C550 devices, use host networking,
32 GiB of shared memory, unlimited memlock and expose /dev/mxcd, /dev/dri
and /dev/infiniband. Mount the authorized W8A8 checkpoint read-only at /model.
Use a trusted network. Rank 0 serves on all interfaces on port 8058.

Enter Bash in each fresh base container, get the same plugin revision and
run these commands at the repository root. The installer checks and builds
the pinned FlagCX sources, selects the matching FlagGems-vllm revision and
installs the plugin. No Docker socket or additional Python wheels are needed.
HY4 Final pins the [decode](https://github.com/flagos-ai/FlagGems-vllm/blob/4aa00e328bbced77e9f431ccfdf4cb51293d0e6c/src/flaggems_vllm/ops/top_k_per_row_decode.py)
and [prefill](https://github.com/flagos-ai/FlagGems-vllm/blob/4aa00e328bbced77e9f431ccfdf4cb51293d0e6c/src/flaggems_vllm/ops/top_k_per_row_prefill.py)
selectors separately from the other operators. The installer checks both
downloads and prepares model-private copies. On MetaX non-TLE launches,
the redundant NUM_ROWS specialization stays constant while the launch grid
and buffer shapes use real row counts. The check rejects source drift or
a newly added read of the constant. Startup verifies both installed digests.
The original downloads and other models' providers stay unchanged.

For offline installation pass the absolute directory from sources.sh fetch
after --all.

    bash examples/hy4_c550/install.sh --all

Export NODE_RANK (0 or 1), NODE_IP, MASTER_ADDR (the rank 0 address),
SOCKET_IFNAME and ROCE_HCA (comma-separated). Set GID_INDEX if needed.
Check the command on both stages before starting.

    bash examples/hy4_c550/launch.sh --dry-run

Start rank 1 first and rank 0 immediately afterwards. For startup only use
the command below on both hosts. It waits for HTTP 200 from rank 0 and
stops only its own process group without sending inference requests.

    bash examples/hy4_c550/launch.sh --check

For a persistent service omit --check on both hosts.

## Hyper-connection memory and gate projection

The Final profile keeps the GPU memory utilization target at 0.915. For
65–2048 BF16 rows of four 6144-wide streams, the projection borrows a
private view of the V1 workspace. The view expires before attention or the
expert layer can reuse it. Read and write products are computed in FP32
in blocks of at most 256 rows. Balanced blocks preserve the provider's
reduction order. The write path rounds the product before adding the
residual and converting to BF16. Neither input is overwritten.

The 4K spatial prefill path borrows the same pool after any decode prefix.
It clears the page bitmap at every call and resets hit counts per wave.
A 17-row capture complements the 16-row graph for PP2 batches with 33
active decodes. The iHC gate projects an extra row for odd batches above one
row, then discards it. Only this FP32 GEMM changes shape. Actual token
counts, graph sizes, sequence limit, batch budget and watermark are unchanged.

For 1–64 rows the inference path can use mcBLAS SGEMM for the eight read
and write gates. It requires contiguous FP32 inputs and weights on the
same device and an 8 by 24576 weight matrix. The final head uses the
regular projection. Set VLLM_FL_HY4_LOG_GATE=1 before launch to log the
first mcBLAS handle selection per worker thread and device.

The [module guide](../../docs/hy4-compact915.md) describes the bounded
indexer workspace and provider warmup. The routed expert path borrows
vLLM's second workspace and uses the pinned activation formula without
benchmarking new packed sizes during requests.

## Optional regression tests

Run from the checkout root. The dispatch tests use a mock library to
check the row boundary, layout, operand order and stream changes. The
numerical test runs on CPU when PyTorch and vLLM are installed.

    python3 -B tests/unit_tests/patches/test_hy4_compact915_ihc.py -v

For the full 2048-row prefill case and the real mcBLAS projection, run
inside the installed C550 container with one idle device before launching
the service. The tests use synthetic inputs and do not load a checkpoint.

    source examples/hy4_c550/runtime.sh
    HY4_TEST_DEVICE=cuda:0 python3 -B tests/unit_tests/patches/test_hy4_compact915_ihc.py -v
    HY4_TEST_DEVICE=cuda:0 python3 -B tests/unit_tests/patches/test_hy4_compact915_adapters.py -v

The prefill checks compare reads, writes and the final head against the
generic implementation with zero tolerance. The small gate check compares
SGEMM with an FP64 reference and allows FP32 accumulation error.

## Recheck just 1K and 4K

In a second shell in the running rank 0 container, use a fresh output
directory. This is a subset of the four-length run. It keeps the 128
warmup and 128 measured requests per length, concurrency 64 and 1024
output tokens. Omit `--lengths` to run all four lengths.

    cd /opt/hy4-plugin
    source examples/hy4_c550/runtime.sh
    OUT=$(mktemp -d /output/short.XXXXXXXX)
    python3 -B examples/hy4_c550/benchmark.py --output "$OUT" --lengths 1024 4096

## Rank-zero coverage window

Stop the normal service. Check the fixed prompt offline in the installed
rank 0 container. This uses the checkpoint tokenizer, without loading any
weights. The SHA-256 covers the compact JSON array including its final LF.

    bash examples/hy4_c550/client.sh prompt /model/tokenizer.json

For a new trace, run the following in each container with the original
network settings. Start rank 1 before rank 0. Use a fresh directory per
rank on every run.

    export HY4_TRACE_GRAPHS=current
    HY4_TRACE_DIR=$(mktemp -d "/output/trace-pp$NODE_RANK.XXXXXXXX")
    export HY4_TRACE_DIR
    bash examples/hy4_c550/launch.sh > "$HY4_TRACE_DIR/service.log" 2>&1 &
    SERVICE_PID=$!

After rank 0 is healthy, inspect trace-settings.json on both ranks.
The ranks must differ and the graph lists must agree. Current traces use
the nine normal sizes, including 17. Only for a separate comparison,
repeat in fresh directories with HY4_TRACE_GRAPHS=reference on both
ranks. That omits size 17 while retaining the current Final kernels.

Run in the same rank 0 shell without concurrent traffic.

    OUT=$(mktemp -d /output/coverage.XXXXXXXX)
    bash examples/hy4_c550/client.sh capture "$OUT/window" &&
        bash examples/hy4_c550/client.sh verify-window "$OUT/window"

The server tokenizer must regenerate the pinned prompt before inference.
Warmup and measurement each issue 64 identical concurrent requests of
4096 input and 256 output tokens with seed 0. Only measurement runs the
profiler. Keep both ranks' trace settings, worker traces and client files.
The offline check verifies inputs and response receipts. Operator coverage
still requires reviewing the PP0 TP0 trace against native.json. Stop both
services and unset HY4_TRACE_DIR and HY4_TRACE_GRAPHS on each host before
returning to normal serving.
