# HY4-Preview compact915 on MetaX C550

`HY4_PROFILE=compact915` enables an opt-in HY4 framework profile on the MetaX
vLLM 0.24.0 V1 runtime. It requires the W8A8 `compressed-tensors`
HY4-Preview checkpoint and two hosts with eight C550 devices each. Use the
same vLLM, FlagGems, FlagTree and FlagGems-vllm builds on both hosts. The
`hy4-metax` extra pins the merge commit of
[FlagGems-vllm #1364](https://github.com/flagos-ai/FlagGems-vllm/pull/1364)

```bash
python -m pip install --no-build-isolation -e '.[hy4-metax]'
HY4_PROFILE=compact915 MODEL_DIR=/path/to/checkpoint NODE_RANK=0 \
    NODE_IP="$LOCAL_IP" MASTER_ADDR="$HEAD_IP" bash examples/hy4_c550_serve.sh
```

Run the same command with `NODE_RANK=1` and the worker's `NODE_IP` on the
second host. The example enables expert parallelism, the weight filter and
`allgather_reducescatter`. TP8 stays within a host, RoCE carries cross-host PP,
and the 78 layers split at 39/39. The other defaults are BF16, `WARNING`,
66,560 maximum sequence length, 2,048 batched tokens, 64 active sequences,
0.915 GPU memory utilization and a 0.20 KV watermark. `FULL_DECODE_ONLY`
captures 1, 2, 4, 8, 16, 19, 32 and 64 tokens. The launcher accepts the same
network and memory overrides as the eager example.

The first stage sends the latest rank-local INT32 TopK for the next reuse
layer. Captured graphs read stable stage-local buffers, and the worker
copies the incoming rows before replay. The V1 scheduler uses
the two-stage cadence, while sampled-token feedback travels on a sibling PP
group. The engine drains pending feedback before blocking RPCs and shutdown.
The vLLM 0.24 scheduler has no admission hooks at the two cadence decision
points, so the integration uses a version-specific scheduler subclass.

The TP AllReduce uses PyNccl/MCCL with an independent output on the current
stream. The optional FlagCX P2pAG AllGather requires a matching native
FlagCX library and support on every TP rank. It handles eligible graph-external
contiguous FP32/BF16 calls in a single-host TP8 group. Other calls use the
existing communicator. The FlagCX library may be omitted where this path
is unavailable.

## Frozen module coverage

The module numbers identify the 23 optimizations in the frozen performance
run. The table records the framework integration and remaining provider work.

| Modules | Framework integration and provider status |
| --- | --- |
| 0, 2, 9, 10 | Existing linear, expert routing, expert alignment and norm dispatch retain their public providers. The measured C550-specific quantization, alignment, single-group routing and standalone strided RMSNorm variants require operator-side work. |
| 1, 3, 8 | vLLM retains vocabulary projection and sharded embedding, with eligible gathers routed through FlagCX. Fused vocabulary/embedding kernels and dynamic sharded lookup require operator-side equivalents. |
| 4, 7 | BF16 decode scores consume vLLM INT32 sequence lengths. The TopK adapter uses the public sentinel option where supported and otherwise replaces selected negative-infinity positions with `-1`. [FlagGems-vllm #1660](https://github.com/flagos-ai/FlagGems-vllm/pull/1660) |
| 5, 6, 11, 15 | Eligible W8A8 dense projections use the MetaX FlagGems provider, the checkpoint's SwiGLU clamp is retained, and an available joint Q/KV RMSNorm is selected for eligible inference calls. The frozen fused SwiGLU-to-INT8 handoff still needs its provider. |
| 12, 16, 17, 22 | The framework owns BF16 indexer pages, vLLM metadata and tiled prefill score workspace through the public BF16 paged score/cache APIs. Prefill score matrices are capped at 128 MiB, including the active window. The measured scheduled MQA scorer and its startup prewarm are provider follow-ups. |
| 13, 18, 19, 20, 21 | The C550 BF16 sparse MLA provider serves attention and preserves sinks. HQ8 split/tiled decode and adaptive routing, short QPACK4, and long spatial/token-union and direct-paged attention require the corresponding sparse MLA providers. The bounded workspace above applies to indexer scoring. |
| 14 | Eligible TP AllGather is routed to FlagCX P2pAG. |

The historical profile also used FlagGems for RMSNorm and plain SiLU and
kept the MetaX mcBLAS iHC gate. Check provider selection for these paths when
validating a deployment.

Each worker checks BF16 paged scores against a small deterministic reference
before loading weights. The probe allocates contiguous Q and cache pages on
the accelerator and tests non-sequential physical pages, partial pages and
absent requests. If this check fails, the eager profile remains available
for validating the checkpoint and lower-level dependencies.

## Validation

Run the host regressions from a vLLM 0.24.0 environment with the plugin installed.

```bash
python -m pytest -q tests/unit_tests/patches/test_hy4_compact915_*.py \
    tests/unit_tests/distributed/test_hy4_collectives.py \
    tests/unit_tests/patches/test_hy_v4_selected_paths.py \
    tests/unit_tests/quantization/test_w8a8_linear.py
```

For the two-node acceptance run, check eager startup and compare prefill and
decode output with a small deterministic input. Exercise each graph bucket,
padding, mixed requests, request cancellation, a drain after the last
sampling step and clean shutdown. Verify both PP roles agree on feedback
and that TP routes match on all eight ranks. At 64K, record peak memory,
the KV watermark and indexer workspace. Verify the chosen norm, activation,
gate, W8A8 and sparse attention providers on both PP roles.

For the performance run, send 128 requests at concurrency 64 for each
prompt length (1,024, 4,096, 16,384 and 65,536 tokens), request 1,024 output
tokens, and record completed/failed requests, total throughput and P99
TTFT. Record checkpoint and provider versions, the exact workload, Math-500,
GPQA grading rules and coverage on both PP roles when comparing against the
frozen results. The profile needs a fresh run after the dependency pin or
the sparse attention providers change.
