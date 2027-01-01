# HY4-Preview compact915 on MetaX C550

## Select the Final profile

Use the [C550 container instructions](../examples/hy4_c550/README.md) on two
hosts with eight C550 devices each. Mount the authorized HY4-Preview W8A8
`compressed-tensors` checkpoint at `/model` on both hosts. Use the same
base image and checkout. From the repository root in each container, run
`bash examples/hy4_c550/install.sh --all`. The installer builds FlagCX and
selects the FlagGems-vllm sources pinned in [sources.sh](../examples/hy4_c550/sources.sh).
The `hy4-metax` Python extra alone does not build FlagCX.

Set `NODE_RANK`, `NODE_IP`, `MASTER_ADDR`, `SOCKET_IFNAME` and `ROCE_HCA`
as described in the container instructions. Check the command on both
hosts, then start headless rank 1 followed by rank 0.

```bash
bash examples/hy4_c550/launch.sh --dry-run
bash examples/hy4_c550/launch.sh
```

[launch.sh](../examples/hy4_c550/launch.sh) selects `compact915-final`,
checks the runtime and checkpoint, and defaults to HTTP port 8058 and
master port 29658. For a startup check only, use `launch.sh --check` on
both hosts in place of the persistent launch. Each stage waits for rank 0
to return HTTP 200 from `/health` and stops its own process group.

The lower-level [serve script](../examples/hy4_c550_serve.sh) defaults to
`eager` when invoked directly. Its `HY4_PROFILE` setting controls two
[plugin switches](../vllm_fl/models/hy4/compact915.py).

| Profile | Plugin switches | Execution |
| --- | --- | --- |
| `eager` | Both off | TP16/PP1, eager execution |
| `compact915` | `VLLM_FL_HY4_COMPACT915=1` | TP8/PP2, asynchronous V1 scheduling, BF16 indexer, PP handoff and compact communication paths |
| `compact915-final` | Also `VLLM_FL_HY4_FINAL=1` | Adds the guarded C550 kernels, prefill planner and hyper-connection paths described below |

## Scheduler and worker execution

Both compact profiles require MetaX vLLM 0.24.0, the V1 model runner and
the `mp` executor. Each stage holds 39 of 78 layers. TP stays within each
host. The launcher enables expert parallelism, EP weight filtering and
`allgather_reducescatter`. It uses BF16, automatic KV dtype, chunked
prefill, no prefix caching, no custom AllReduce and no speculative decoding.
The validator rejects DP or context parallel sizes above one and DBO.

| Default | Value |
| --- | --- |
| Maximum sequence length / batched tokens / sequences | 66,560 / 2,048 / 64 |
| GPU memory utilization / KV watermark | 0.915 / 0.20 |
| Graph mode / capture sizes | `FULL_DECODE_ONLY` / 1, 2, 4, 8, 16, 17, 19, 32, 64 (Final) |

- The [engine patches](../vllm_fl/patches/hy4_compact915.py) install
  [Compact915Scheduler](../vllm_fl/patches/hy4_compact915_scheduler.py)
  and set the maximum concurrent batch count to three. The running queue
  admits up to `max(1, ceil(resident_decodes / 2))` established decodes per
  step. For a ready waiting or resumed decode, admission includes that
  candidate in the prospective resident count. A request sampled at step
  `s` becomes eligible again at `s + 2`. Prompt chunks and replay of earlier
  history follow the prefill rules. At 33 resident decodes, the two
  steady-state batches of 17 and 16 can use exact graph sizes.
- [WorkerFL](../vllm_fl/worker/worker.py) sends flattened residual streams
  and rank-local INT32 `hy4_topk` rows from PP0 to the corresponding PP1
  rank. It excludes those indices from TP AllGather.
  [ModelRunnerFL](../vllm_fl/worker/model_runner.py) checks the incoming
  shape, dtype and device and copies the rows, including graph padding,
  into a stable buffer before replay. Shared sparse layers reuse that TopK.
- [Sampled-token feedback](../vllm_fl/patches/hy4_compact915_feedback.py)
  uses a sibling PP group and a separate stream. Pending rows are tracked
  by request across steps. The executor drains pending feedback before
  blocking operations and shutdown.
- [Runtime setup](../vllm_fl/models/hy4/runtime.py) requires both public
  `qsa_store_cache_rows` and `bf16_paged_mqa_logits` operators even when
  Final supplies a local implementation. Before loading weights each worker
  checks its selected scorer against a CPU reference using three rows,
  non-sequential pages and lengths 127, 59 and 0. This exercises the small
  decode branch only.

## Frozen module coverage

The IDs below refer to the archived worker modules. Each row describes
the current call site and its conditions. A successful launch alone cannot
establish which branches handled a particular workload.

| ID | Archived module | Current implementation in `compact915-final` |
| --- | --- | --- |
| 0 | `quantize` | [quant.dynamic](../vllm_fl/models/hy4/c550/quant.py) computes symmetric INT8 codes and one FP32 scale per row. The FL linear path accepts BF16 device inputs with width 1–16,384. The local EP path also calls it. There is no global quantizer override. |
| 1 | `hy4_vocab` | **Folded into 8.** The lookup tests original and added vocabulary ranges and computes the padded local offset. The separate mask hook is absent. This concerns input embeddings only. |
| 2 | `ep_align` | [FlagGemsW8A8Experts.apply](../vllm_fl/quantization/w8a8/moe_experts.py) selects the local alignment in [run_ep](../vllm_fl/models/hy4/c550/experts.py) for 1–2,048 BF16 device rows, 256 experts, eight routes, a contiguous INT32 expert map and the HY4 weight layouts. `align` counts, pads and sorts local routes before the provider GEMMs. Other layouts use provider alignment when 6 applies. The two GEMMs reuse vLLM’s separate `workspace2` when its dtype, capacity and layout match. `workspace13` aliases the output. |
| 3 | `embedding_rows` | **Folded into 8.** The tiled load writes zero for nonlocal IDs, including single-row batches. There is no separate one-row kernel. |
| 4 | `decode_lengths` | [FinalIndexerCache](../vllm_fl/models/hy4/c550/indexer_metadata.py) selects a model-local vLLM 0.24 builder when policy enables `sub`. It subtracts adjacent INT32 device offsets with FlagGems into the existing decode buffer. CPU calls, other signatures and the original vLLM builder keep `torch.diff`. |
| 5 | `flaggems_dense` | [FLW8A8DynamicLinearKernel](../vllm_fl/quantization/w8a8/linear.py) calls MetaX `mm_w8a8_int8_out` directly for eight listed projection shapes, 1–2,048 rows, no bias, BF16 output and compatible column-major weights and scales. Other compact calls in this kernel use `triton_scaled_mm`. |
| 6 | `d65` | On nonempty routed batches with a positive `swiglu_limit`, both local and provider-aligned routes use [packed_clamp](../vllm_fl/models/hy4/c550/clamp.py) before the second INT8 quantization. Its fixed launch reuses the pinned provider’s limit conversion and pointwise math without tuning on new batch sizes. The provider-aligned branch uses FlagGems-vllm alignment and quantization because the functional experts API cannot carry the limit. |
| 7 | `negative_infinity` | Prefill and decode request inline masking where available. For the pinned provider [mask_selected](../vllm_fl/models/hy4/c550/scores.py) reads only valid selected scores, applies the row offset on prefill, and marks selected negative infinity as `-1`. |
| 8 | `dynamic_sharded_embedding` | [HYV4Model.embed_input_ids](../vllm_fl/models/hy4/model.py) uses [rows.lookup](../vllm_fl/models/hy4/c550/rows.py) and TP AllReduce for nonempty contiguous INT32/INT64 device IDs, a standard unquantized sharded BF16 embedding with unit column stride and no forward hooks. Other cases call the embedding module. |
| 9 | `dynamic_single_group_topk` | [Grouped TopK dispatch](../vllm_fl/dispatch/backends/flaggems/impl/fused_moe.py) selects `experts.fused` for nonempty FP32 device scores over 256 experts, one group, sigmoid, FP32 correction bias, finite scaling, Top8 and renormalization. Other calls retain provider routing. |
| 10 | `kv_rms` | **Fallback after 11.** [Attention](../vllm_fl/models/hy4/attention.py) can use `rows.strided_rms` for 65–2,048 BF16 KV rows of width 512, stride `(576, 1)`, weighted RMSNorm and epsilon `1e-5` in hook-free inference. Otherwise it calls the norm module. |
| 11 | `joint_qkv_dynamic` | `_project_qkv` prefers the public `fused_q_kv_rmsnorm` when enabled and callable for BF16 inference with matching weighted norms, no variance overrides and no forward hooks. The two input projections remain separate. |
| 12 | `scheduled_mqa` | **Replaced by BF16 scheduling.** [scores.decode_logits](../vllm_fl/models/hy4/c550/scores.py) builds its own schedule for at least eight rows and capacity above 8,192. Capacity is `min(max_length, block_table_columns × 64)`, independent of the actual prompt length. Smaller cases use the plain BF16 kernel. The archived FP8 consumer is inactive. |
| 13 | `split_decode` | [try_decode](../vllm_fl/models/hy4/c550/decode.py) sends one eligible HQ8 row to `split_decode` with 32 keys per tile, followed by a merge. |
| 14 | `flagcx_gather` | [MetaXCudaCommunicator](../vllm_fl/distributed/hy4_collectives.py) uses FlagCX P2pAG outside graph capture for eligible TP AllGather calls when all eight ranks agree. See the communicator checks below. |
| 15 | `silu_quant_dynamic` | `HYV4DenseMLP` calls `try_swiglu_down` for hook-free inference with an FL W8A8 row-parallel down projection. For 1–2,048 contiguous BF16 rows and local width 256 or 2,304 it fuses SwiGLU and quantization before the 6,144-wide projection. Other cases use separate operations. |
| 16 | `bf16_cache` | The indexer uses contiguous BF16 pages of 64 keys, one head and width 128. Final uses local `write_keys` for device pages and contiguous INT64 slots, otherwise the public store. Local gather and prefill scoring serve the device path. |
| 17 | `prewarm_bf16_full` | [fill.prewarm](../vllm_fl/models/hy4/c550/fill.py) exercises FP32 score initialization for 1–64 rows before capture, serializes shared tuner writes and reports unexpected keys when the provider exposes its cache. |
| 18 | `tiled_decode` | For 2–64 eligible HQ8 rows, `try_decode` runs 32 tiles of 64 selected keys, uses 128-wide feature chunks and merges FP32 partial results. |
| 19 | `spatial_prefill` | [run_prefill](../vllm_fl/models/hy4/c550/prefill.py) uses the spatial path for rounded prefill bounds above 2,048 through 4,096. It counts repeated selections per query and processes page unions in waves with at most 32 MiB of score scratch. |
| 20 | `paged_topk_prefill` | For upper bounds above 4,096 the direct path translates logical indices to physical slots. The [workspace](../vllm_fl/models/hy4/c550/workspace.py) reserves disjoint scratch views while profiling. A wave contains up to 63 rows so partial sums and statistics together fit 32 MiB. |
| 21 | `decode_batch_routing` | **Folded into 13 and 18.** One dispatch covers all row counts from 1 through 64, including 32 and 64. It runs before head padding. Unsupported calls use the parent sparse implementation. |
| 22 | `bounded_bf16_workspace` | `score_row_slices` limits the live FP32 prefill score planes to the smaller of `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` and 128 MiB. It includes the active window when packing multiple windows and preserves selector groups of four rows. Gather, selector, attention and model storage are separate. |

## Cold start

The [provider warmup](../vllm_fl/models/hy4/c550/prewarm.py) runs once per
worker before KV sizing. With 8 heads of width 576 it visits all 12
power-of-two size buckets reachable by 1–2,048 query rows. The 128-row
expert sum covers the intermediate 128–1,023 row bucket missed by the
2,048-row profile and the smaller decode graphs. No private cache files
are needed. Keep provider upgrades separate from numerical validation.

## Dispatch boundaries

- **Sparse MLA.** [FinalImpl](../vllm_fl/models/hy4/flashmla_sparse.py)
  targets contiguous BF16 queries with eight local heads of width 576,
  512 value channels, 2,048 INT32 selections and scale 0.0625. Decode
  accepts optional FP32 sinks and INT32 lengths. Prefill requires eight
  FP32 sinks, causal metadata and 64-token pages. The [planner](../vllm_fl/models/hy4/c550/plan.py)
  accepts 2–2,048 total rows and at most 64 leading decode rows. It rounds
  the largest prefill sequence upper bound up to a multiple of 512, excluding
  the decode prefix. With all active bounds at most 2,048 it packs four
  queries and uses actual device lengths for the causal limit. A decode
  above 2,048 with shorter prefills uses the union of selected pages for QK
  and preserves TopK order for PV. That decode does not enlarge the prefill
  workspace. Larger prefill bounds select 19 or 20.
  A mixed batch uses the parent slot conversion for the decode prefix.
  Invalid plans and unsupported layouts fall back to the parent path.
- **TP collectives.** FlagCX requires matching Gloo and device ranks on
  one host, a loadable library on every rank, `FLAGCX_USE_HETERO_COMM=1`
  and `FLAGCX_UNIRUNNER_ALGO=8`. Other gathers use the parent communicator.
  Eligible TP AllReduce uses PyNccl/MCCL on the current stream with a
  separate output. Both paths require nonempty contiguous BF16 or FP32
  tensors on the communicator device.
- **Operator selection.** The [MetaX defaults](../vllm_fl/dispatch/config/metax.yaml)
  prefer FlagGems for regular RMSNorm and SiLU. The worker applies its
  operator policy at startup. The archive's forced function bindings and
  tuning snapshots are absent. In particular, carrying over an old blacklist
  for `w8a8_dynamic_per_token_linear` can bypass the FL paths in 0, 5 and 15.
- **Hyper-connections.** These changes are separate from the 23 IDs.
  For 1–64 rows the [gate projection](../vllm_fl/models/hy4/c550/ihc_gate.py)
  uses mcBLAS SGEMM on the current stream for contiguous same-device FP32
  operands with weight shape `[8, 24576]`. On C550 odd multirow
  projections take a much slower mcBLAS path. Only for this GEMM the
  implementation appends a copy of row zero, then returns just the real
  rows. A 17-row graph still processes 17 tokens. Single rows and even
  counts keep the direct launch. Different GEMM kernels may round FP32
  accumulation differently. Check the projection against an FP64 reference.
  The final head uses the ordinary projection. For BF16 streams shaped `[T, 4, 6144]` with `T > 64` and
  gradients disabled, the projection temporarily borrows the V1 workspace.
  The read, write and final head operate on balanced blocks of at most
  256 rows. An FP32 product is stored before the residual addition to
  preserve separate rounding. The 4K spatial path reuses V1 scratch after
  completing any decode prefix and clears the page bitmap on every call.
  [Fixed product launches](../vllm_fl/models/hy4/c550/ihc_scale.py) read
  BF16 streams and store FP32 products before reduction. They never use
  the destination buffer as an input to a tuning trial.

- **Pipeline receives.** On stage 1, [receive_final](../vllm_fl/worker/hy4_pp_receive.py)
  verifies the header before receiving each TP shard. The local TP group gathers
  directly into the graph input, with a separate receive shard and a rank-local
  index tensor. For 2048 rows this replaces two 96 MiB temporaries with a
  12 MiB shard. The 16 MiB index payload is unchanged. The stream used by a
  previous step must complete its reads before this buffer is reused.
- **Linear warmup.** Before allocating the KV cache, cover the MetaX linear
  tuner's row keys for the seven unquantized projection shapes. Cap the
  vocabulary head at 64 rows, keep the gate on its direct path at 1–64 rows
  and prepare the final head only on the last stage. This avoids first-time
  tuning of new mixed-prefill shapes during generation.
- **Indexer selection.** Both Final selectors retain the public source
  revision and tie behavior used before stabilization. The fixed 66560-wide
  decode returns positions in increasing order. The prefill route uses
  request-relative positions. Both mask negative infinity after selection.
  The [installer](../examples/hy4_c550/prepare_topk.py) rejects a change to
  either non-TLE kernel that would consume the unused NUM_ROWS value. Only
  this redundant constexpr becomes zero. Real launch and buffer dimensions
  stay dynamic. Generic dispatch for other profiles remains unchanged.
  Each prefill slice releases its argument tuple together with its score
  tensor before the next allocation.

## Validation

Run the host regressions in the installed vLLM 0.24.0 environment.

```bash
source examples/hy4_c550/runtime.sh
python -m pytest -q tests/unit_tests/patches/test_hy4_compact915_*.py \
    tests/unit_tests/distributed/test_hy4_collectives.py \
    tests/unit_tests/patches/test_hy_v4_selected_paths.py \
    tests/unit_tests/quantization/test_w8a8_linear.py
```

Run the device checks before reserving the KV cache on one idle C550.
They cover padded decode lengths, the clamped W8A8 fallback and the
packed activation at eight batch sizes. The activation test blocks online
benchmarking on the new path, then compares BF16 values, INT8 codes and
FP32 scales with the public provider. The reference may autotune.

```bash
HY4_TEST_DEVICE=cuda:0 python3 -B tests/unit_tests/patches/test_hy4_compact915_adapters.py -v
```

The [example README](../examples/hy4_c550/README.md) includes a separate
device regression and a 1K/4K benchmark subset. Keep startup, numerical
checks and throughput measurements separate. For comparisons record both
stage revisions, provider builds, checkpoint, graph buckets, actual kernel
selection, cache state and workload. Check the routed clamp, padded rows,
mixed prefill/decode and PP feedback on both stages. The table documents
source paths only. Report performance and accuracy only for the revision and
workload measured.
