# MiniCPM5-2B S2 integration

The plugin starts from `13eb9be6` and uses FlagGems commit
`32b8fef0c3351e2b41ab566e4885d1e06e6f2e10`, which combines the competition
image integration with upstream `master` and the additional operator paths. Install both
repositories and use the competition's regular `vllm serve` entry point with
`VLLM_PLUGINS=fl`.

## Default execution paths

- BI-V150 uses load-time W8A8, K8V4 paged KV, and the corresponding dense GQA
  reader and writer. Cache sizing, page layout, RoPE fusion, and decode all
  use the same format.
- C500 uses load-time W8A8 and the MetaX FlashAttention path with BF16 KV,
  contiguous-page fast paths, and adaptive split-KV. Compilation and
  quantization are restricted to the supported single-device model geometry.
- Both devices use the shared sampler and step preparation. Requests with
  explicit generators use vLLM's native sampling implementation.

The default comes from lxyIsVibing's tested pair of plugin and FlagGems
revisions. Its reported 4K and 16K throughput with prefix caching disabled
was 11,652.54 and 10,464.77 total tok/s on BI-V150 and 14,698.56 and
12,750.22 on C500, with 102/105 and 103/105 MATH-500 Level 3 respectively.
Those are source submission results. The integrated revisions need fresh
measurements. The chosen geometry matches the published MiniCPM5-2B
configuration, which declares `LlamaForCausalLM`.

### Optional BI-V150 sparse decode

Install the paired [FlagGems PR #10675](https://github.com/flagos-ai/FlagGems/pull/10675)
at `c0262cb9` and set `FL_ILUVATAR_SPARSE_K8V4=64` before starting
`vllm serve` to enable sparse decode for MiniCPM5-2B. Keep the
default 2,048-token batch budget. In supported single-token decode batches
of up to 64 rows, anchor layers select historical groups of four KV pages
for subsequent layers. Long rows retain the first group, 64 scored history
groups, and the 16 most recent groups. Rows of up to 8,192 tokens and prefill
use the full page table. The KV cache keeps the full history for reuse and
recomputation.

On BI-V150 with CoreX 4.5.0 and FlagTree 0.7.1a2, the baseline and sparse
decode completed every request in the last three rounds at concurrency 64,
with 1,024 output tokens per request and prefix caching disabled.

| Input | Baseline / sparse total tok/s | Baseline / sparse mean TTFT | Baseline / sparse P99 TTFT |
| --- | ---: | ---: | ---: |
| 4K | 11,537 / 11,524 | 1.96 / 1.87 s | 10.18 / 10.12 s |
| 16K | 10,531 / 11,451 | 19.44 / 19.52 s | 72.14 / 72.07 s |

The baseline and sparse decode each completed all 15 multi-hop retrieval
cases at 4K, 16K, and 32K with prefix caching on and off.
MATH-500 Level 3 scored 101/105 for the baseline and 103/105 for
sparse decode with prefix caching off, and 101/105 and 102/105 with it on
(one sampling run per configuration at temperature 1.0).

With 2,202,009,600 bytes of KV cache, concurrency 32, and 64 requests of
varying prompt lengths, both configurations completed all requests and
recovered from three preemptions each. Sparse decode raised throughput from
7,857 to 8,575 total tok/s in this run. C500 performance is pending validation.

### Optional BI-V150 service for fixed-length batches

The [dual-mode example](dual_mode/README.md) runs the integrated K8V4 service
and a separate #827 service on two BI-V150 cards. Fixed-length jobs can select
the batch URL explicitly. The example includes the 32K per-prompt prefill and
MLP workspace patches, launch instructions and results for both routes.

## Source decisions

| Source PR | Integrated change or disposition |
| --- | --- |
| [j2026113 #797](https://github.com/flagos-ai/vllm-plugin-FL/pull/797) | Fused gather/scatter for remapped asynchronous token positions on BI-V150. The standalone C500 runtime, its W8A8 conversion, and four vLLM overlays remain outside this stack because they replace parts of the selected compilation, cache, and attention paths. |
| [xioshark #821](https://github.com/flagos-ai/vllm-plugin-FL/pull/821) | Iluvatar exponential kernel tuning keys use `align32`. MetaX autotuning includes the three-stage 128×256×32 GEMM candidate alongside upstream variants. The selected attention paths and the native seeded sampler handle layout and RNG compatibility. |
| [XLANG2026 #822](https://github.com/flagos-ai/vllm-plugin-FL/pull/822) | Use the same cache key for reflected and newly created tuning models. Its standalone decode, weight repacking, gate/up fusion, and sampler compete with the selected execution paths. |
| [DPXFLY #823](https://github.com/flagos-ai/vllm-plugin-FL/pull/823) | Ported the runtime-sized vector gather to the FlagGems index entry point. It preserves negative indices, strides, and bounds checks. The alternative K8V4 allocation and admission rules and C500 INT8 cache belong to their own KV formats. |
| [platinum #824](https://github.com/flagos-ai/vllm-plugin-FL/pull/824) | Reuse split RoPE views for the lifetime of the cache tensor. Retain the selected K8V4 reader/writer and FX fusion in place of K8V5, WMMA decode, alternate sampling, and the independent dispatch and token-budget policy. |
| [lxyIsVibing #825](https://github.com/flagos-ai/vllm-plugin-FL/pull/825) | Supplies the shared W8A8 pipeline and selected BI-V150 and C500 attention, compilation, cache and sampler paths. |
| [heyewuyue #827](https://github.com/flagos-ai/vllm-plugin-FL/pull/827) | Adapted cross-layer sparse page selection to BI-V150's K8V4 format as an opt-in decode path. Ported the bias-free BF16 linear route to upstream MetaX GEMM for matching MiniCPM projection shapes and sufficiently large batches. |
| [EchoStone #828](https://github.com/flagos-ai/vllm-plugin-FL/pull/828) | FlagGems Philox counter and alias-safe multiply autotuning fixes. Retain the baseline radix histogram while the repeated sort test is unstable on the local Triton version. The selected MetaX metadata already reuses cumulative lengths across layers. Retain dense attention and the selected weight layout. |
| [starwing #831](https://github.com/flagos-ai/vllm-plugin-FL/pull/831) | Restore generated tokens when the V2 scheduler sends a preempted request back to the plugin runner, and restrict the MetaX standalone-compile workaround by PyTorch version. The native attention and optional INT8 cache compete with the selected C500 path. |

## Validation

Local validation uses standard PyTorch and Triton on an NVIDIA GPU. The
targeted FlagGems suite passed 49 tests for indexing, exponential RNG,
multiply aliasing, and fused token movement. The plugin suite passed 61
dispatch and model-selection tests. In a separate sort run, consecutive
cases failed in the PyTorch/Triton path, and the original image commit
also crashed in the same sequence. A single baseline case passed.

The competition images and accelerators are required for the vendor kernel tests,
CUDA Graph replay, and end-to-end comparisons. Use the same benchmark and
prefix-caching setting for the baseline and integrated 4K/16K runs, and
measure TTFT and MATH-500 Level 3 on each card.

## FlagGems upstream merge

The FlagGems PR incorporates upstream `master` at `a1d6bda7`. The plugin
imports the paired vendor attention and sampling modules from the updated
FlagGems `deprecated` packages. The merge keeps upstream generic norm, linear,
BMM, and rotary implementations, vendor BF16 GEMM, and LibEntry. The MiniCPM5
W8A8 and KV integration keeps its own vendor kernels and registration.
The upstream index offset checks and RNG tail coverage remain in place.

After the merge, the targeted FlagGems suite passed 88 tests and skipped 5.
The plugin dispatch and model-selection suite passed 61 tests.
Both contiguous and strided vector gather cases with negative indices passed
after the additional operator changes. MetaX GEMM routing and vendor tuning
still require validation on the target hardware.
