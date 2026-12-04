# MiniCPM5-2B inference optimization on Iluvatar BI-V150

This draft contributes the complete Tianshu implementation developed by the
SanGuoShaNB team for FlagOS Season 2, Track 2. It targets the competition branch
`flagos-2026-s2`, based on `13eb9be69ecc5b5ca4f79c44e9ee40081eaa1bf0`.

The purpose of this first PR is to expose the full implementation and its
reproduction evidence for maintainer review. Subsequent changes can extract
independent improvements into the framework's normal extension points.

## Scope and activation

- GPU: one Iluvatar BI-V150, 32 GiB.
- Model: the original MiniCPM5-2B checkpoint and tokenizer used in the competition.
- PyTorch: `2.10.0+corex.4.5.0`; vLLM: `0.24.0+empty`.
- FlagTree: `0.6.2a3+iluvatar3.6`, providing Triton 3.6.0.
- Driver / IX-ML: 4.5.0 / 4.4.0; Python 3.12.11.
- NumPy 1.26.4, Transformers 5.14.1, EvalScope 1.11.1.
- FlagGems: v5.3.5 (`a7620cc191a0b42e040194622c5758b22a7a25dc`),
  with the two-file patch included in this PR.

**Activation in this snapshot:** importing the FL plugin from a CoreX
`vllm serve` process activates the frozen profile by default. To retain the
ordinary plugin behavior, set `VLLM_FL_TIANSHU_DEFAULTS=0` before starting the
process. The profile checks exact source hashes, dependency versions, and vendor
binary hashes, and requires the matching model and generated weight buffers.
Using it on a different CoreX model or software image is outside its validated
scope. An explicit model-aware opt-in is a remaining upstream integration task.

The profile uses custom low-precision kernels and packing. It includes group-128
W4 weight quantization and K8/V16 KV storage; it is not a lossless weight-layout
change and is not a BF16-equivalence claim. The original checkpoint is retained;
derived buffers are generated from its weights. Numerical quality was evaluated
separately with the official Math-500 Level 3 command.

## Implementation map

All paths below are relative to `vllm_fl/tianshu/` unless otherwise stated.

| Area | Entry points | Implementation |
| --- | --- | --- |
| Plugin activation and provenance | `bootstrap.py`, `resources.py`, `r14_defaults.json` | CoreX serving-process detection, 94 profile settings, source/ABI checks, parent/child import handoff |
| Prefill GEMM and M-range dispatch | `runtime/m_range_prefill_service_v2/`, `runtime/native_int8_prefill_service_v2/`, `runtime/prefill_Qbase2_reciprocal_model/` | Shape-dependent linear kernels, packing/fusion, and tile policies |
| Weight preparation | `quantization/buffers.json`, `../../tools/prepare_tianshu_weights.py` | Derive 45 W4 buffer files from the original checkpoint, with fixed file/array hashes |
| Attention and KV layout | `runtime/k8v16_pipeline/`, `runtime/k8v16_pair_load/`, `runtime/attention_combo_model_v2/` | Custom KV codec/readers, prefill/decode integration, and shape-dependent dispatch |
| Decode specialization | `runtime/K_dual_decode_model/`, `runtime/first_anchor_model_v2/`, `runtime/longK_anchor_combo_model_v2/` | Decode launch/layout specialization and long-context policies |
| CUDA graphs and admission | `runtime/decode_padding_full/`, `runtime/graph_admission_v2/` | Padded decode graph execution and memory-aware admission |
| Memory profiling and scheduling | `runtime/small_arena_service/`, `runtime/future_kv_reservation/`, `runtime/k8v16_budget_default/`, `runtime/seq_limit_default/` | Scratch accounting, future-KV reservation, and scheduler defaults |
| Sampling | `runtime/unit_temperature_v2/`, `runtime/r8_exponential_race/` | Skip neutral temperature scaling when metadata proves temperature=1, and fused exponential-race sampling |
| FlagGems dependency | `docs/tianshu/patches/FlagGems-v5.3.5-iluvatar-compact-varlen.patch` | Compact variable-length attention CTA grid and GPU sequence lookup |

The preserved implementation uses a chain of 42 import finders. Its source
format and ordering are intentionally unchanged because the release contracts
bind those sources and the measured implementation. The module names retain
some experiment-era terminology. Files shipped in this snapshot are not an
assertion that every optional route was active in the reported run.

The profile also changes unspecified scheduler defaults to
`max_num_batched_tokens=4096` and `max_num_seqs=64`. KV block counts are rounded
down to a capacity quantum of 256. These are disclosed implementation settings;
the explicit serving arguments below remain unchanged. Full details of the
historical package are in [frozen-release/REPRODUCE.md](frozen-release/REPRODUCE.md).

## Results with raw evidence

The table below reports the complete independent reproduction from
**2026-11-03**, whose raw files are included in this PR. These are contributor
measurements, not the organizers' final grading or a new GPU run for this PR.

| Case | Input / output | Concurrency | Requests per round | Baseline total tok/s | Reproduced total tok/s | Speedup | Mean TTFT (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 4096 / 1024 | 64 | 256 | 2028.01 | 7043.65 | 3.473x | 3053.93 |
| 16K | 16384 / 1024 | 64 | 128 | 915.15 | 5000.62 | 5.464x | 101054.71 |

Each case ran four complete rounds. The original benchmark excludes the first
round and averages rounds 2-4. All eight raw rounds are retained: 1536/1536
requests succeeded, with no failed requests. The metric is **total** token
throughput, including input and output tokens, not decode-only output throughput.
Baseline values are from the [official competition page](https://flagos.io/race-detail-season2?id=539vlt2p&lang=cn).

Math-500 Level 3, evaluation batch size 8: **101/105 = 96.190476%**.
All 105 requests succeeded. Two reached the original 32768-token limit and
remain in the denominator. All four scored failures remain in the reported
denominator; the original report preserves its aggregate scores. This metric
does not establish per-kernel numerical equivalence.

Evidence:

- [Original technical report in Chinese (PDF)](report.pdf), retained as a
  historical report of the frozen Tianshu implementation.
- [Raw performance rounds](evidence/20261103/raw_runs_20261103_090600.csv)
- [Original benchmark summary](evidence/20261103/summary_20261103_090600.csv)
- [Original EvalScope report](evidence/20261103/math_500.json)
- [Cross-check of counts, metrics, and source-artifact hashes](evidence/20261103/independent_result_check.json)
- [Evidence checksums](evidence/20261103/SHA256SUMS)

The official benchmark script is unmodified. Its SHA256 is
`0813eba574e9d1eb50c297c515baa426da1bcb61ce8c78a398b482f246005565`.
No model checkpoints, generated weight arrays, compiler caches, dataset contents,
or model responses are included in this PR.

## Reproduction on the archived competition image

Run these commands inside the matching BI-V150 image. Keep `FlagGems` and
`vllm-plugin-FL` as sibling source directories. Use a fresh deployment directory;
do not overwrite an existing development checkout.

```bash
mkdir -p /workspace/tianshu-pr
cd /workspace/tianshu-pr
git clone --branch contrib/tianshu-r14-20261204 --single-branch \
  https://github.com/Ca1iber/vllm-plugin-FL.git
git clone --branch v5.3.5 --single-branch https://github.com/flagos-ai/FlagGems.git
git -C FlagGems apply --check \
  ../vllm-plugin-FL/docs/tianshu/patches/FlagGems-v5.3.5-iluvatar-compact-varlen.patch
git -C FlagGems apply \
  ../vllm-plugin-FL/docs/tianshu/patches/FlagGems-v5.3.5-iluvatar-compact-varlen.patch
```

Only the two FlagGems Python sources in this patch differ from v5.3.5. They are
loaded from the sibling source tree by the profile. No vendor compiler or binary
replacement is shipped. A separate FlagGems contribution may follow maintainer
agreement on the integration boundary.

The original model must be at `/workspace/MiniCPM5-2B`, and the official dataset
at `/workspace/evalscope-datasets/math_500`. The check below verifies the original
checkpoint/tokenizer and dataset hashes. Model weights and dataset files must
be obtained through their original distribution channels.

```bash
cd /workspace/tianshu-pr/vllm-plugin-FL
python3 tools/check_tianshu_environment.py \
  --model /workspace/MiniCPM5-2B \
  --dataset /workspace/evalscope-datasets/math_500
python3 tools/prepare_tianshu_weights.py \
  --model /workspace/MiniCPM5-2B --output-root /
VLLM_VENDOR= SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_PLUGIN_FL=20261102 \
  python3 -m pip install --no-deps --no-build-isolation .
export VLLM_FL_TIANSHU_SOURCE_ROOT=/workspace/tianshu-pr/vllm-plugin-FL
export VLLM_FL_TIANSHU_GEMS_SOURCE_ROOT=/workspace/tianshu-pr/FlagGems
```

Weight generation must finish successfully (`"complete": true`) before serving.
It creates the 45 buffers under `/dev/shm/vllm-fl-tianshu-assets/weights/`.
Recreate them after `/dev/shm` is cleared. Neither `vllm serve` nor the legacy
serving wrapper generates missing weight buffers.

Start the server in one terminal:

```bash
export VLLM_PLUGINS=fl
vllm serve /workspace/MiniCPM5-2B \
  --port 9031 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --served-model-name minicpm \
  --gpu-memory-utilization 0.85 \
  --max-model-len 131072
```

First startup rebuilds kernels and captures graphs, which takes several minutes
or longer with an empty cache. In a second terminal, wait for successful health
and model-list responses before evaluation:

```bash
curl --fail http://127.0.0.1:9031/health
curl --fail http://127.0.0.1:9031/v1/models
```

Then run accuracy and performance sequentially against that same service:

```bash
evalscope eval \
  --model minicpm \
  --api-url http://127.0.0.1:9031/v1/chat/completions \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets math_500 \
  --dataset-args '{"math_500": {"dataset_id": "/workspace/evalscope-datasets/math_500", "subset_list": ["Level 3"]}}' \
  --eval-batch-size 8 \
  --timeout 3600 \
  --generation-config '{"temperature": 1.0, "top_p": 0.95, "max_tokens": 32768}' \
  --work-dir /workspace/tianshu-pr/math \
  --ignore-errors

cd /workspace
python3 /workspace/tianshu-pr/vllm-plugin-FL/benchmarks/benchmark_throughput_serve.py \
  --model /workspace/MiniCPM5-2B \
  --served-model-name minicpm \
  --port 9031 \
  --test-cases '[[4096,1024,64,256],[16384,1024,64,128]]'
```

Keep all raw rounds and all 105 Math results, including failures or truncation.
Stop the service after evaluation. `tools/serve_tianshu.sh` is preserved for
historical reproduction but includes the old daily 06:00-23:58 reservation
window; the direct command above does not depend on that booking policy.

## Validation of this draft

The PR preparation checks source contracts and historical result consistency
without importing GPU kernels. The existing activation tests can run on a CPU:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest \
  --noconftest tests/test_tianshu_defaults.py -q
```

On a host without CoreX, seven tests pass and the CoreX parent/child integration
test skips. That skip is not GPU or serving validation. The preparation receipt
is [PR_VALIDATION.json](PR_VALIDATION.json), generated by the read-only
`python3 tools/check_tianshu_snapshot.py` command with the patched sibling
FlagGems tree present. The current CPU activation test output is preserved in
[activation-tests.txt](activation-tests.txt).

## Remaining work before general upstream adoption

- Make activation explicitly opt-in and model-aware outside the competition
  snapshot, so another CoreX model is not required to satisfy its contracts.
- Replace the 42-finder import chain with maintained framework extension points,
  and rerun GPU correctness, Math-500, and both complete throughput cases after
  any executable change.
- Agree on where the FlagGems compact-varlen dependency should live upstream.
- Review quantization error, sampling boundaries, and individual kernel
  correctness independently of the aggregate Math score.
- Apply the upstream formatting/lint conventions when extracting individual
  changes; do not silently rewrite the frozen source identities to claim the
  old measurements validate a different implementation.

The full `git diff --check` currently reports whitespace in the frozen
`runtime/topp_single_token/candidate.py`, the original CRLF CSV evidence, and
context lines in the dependency patch. Those bytes are retained for provenance.
The new documentation/helper and other changes pass a separate whitespace check;
the frozen source has not been reformatted or claimed to pass the full lint suite.

This PR is intentionally Draft while these integration questions are reviewed.
