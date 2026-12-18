# MiniCPM5 on Iluvatar with vLLM 0.32

This ports PR #833 onto the vLLM 0.32-compatible `0.5.0-dev` branch.
The validated upstream snapshot is `65cb335f40643f170b81323ec6727f99b96ecf6f`.
Changing the vLLM dependency pin on the original 0.24-based PR is insufficient:
the worker, input metadata, cache specification and Qwen interfaces also changed.

## Dependencies

The validated stack is BI-V150 32 GiB, driver 5.0.1, vLLM `0.32.0+flagos`,
Torch `2.13.0+corex.5.0.1` and FlagTree `0.7.1a1+iluvatar3.6`.
FlagGems PR #11029 (`634d4879b057e163dbb92d4eae01a009de4ac93d`) is required.
It includes CoreX integer-negation and FakeTensor cat/neg compatibility fixes,
Triton 3.0 comparison fixes, and the MetaX packed KV cache head-stride support.
MetaX CI installs the C550 compatibility follow-up from FlagGems PR #11029
(`2ab5ab0d0f40fcba66792f73bc98346688021b3d`) using `requirements/metax-optimizations.txt`.
The MiniCPM5 MetaX V1 worker uses native PyTorch for the `ceil` overloads
to avoid the FlagGems kernel fault during CUDA graph startup.

The image used was
`harbor.baai.ac.cn/flagos-dev/vllm-plugin-fl:v0.32.0-iluvatar-dev`, digest
`sha256:91cdce5d6462a2497aab5ff5fb521c3f8470b7edf619c77c2a0611e57365b7fc`.
This image exposes Triton through `/opt/flagtree`; preserve that directory in
`PYTHONPATH`. Install the image-specific vLLM wheel before installing test extras;
do not replace accelerator packages with public CUDA wheels.

## Run inside the container

Use an isolated Python environment with the image's accelerator packages and
install the plugin and paired FlagGems source with
`python3 -m pip install --no-deps --no-build-isolation -e <source-directory>`.
Set `PLUGIN`, `GEMS` and `MODEL` to the actual plugin source, FlagGems source and
MiniCPM5-2B model directories, then run:

```bash
export PYTHONPATH="$PLUGIN:$GEMS/src:/opt/flagtree${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0 GEMS_VENDOR=iluvatar VLLM_PLUGINS=fl USE_FLAGGEMS=1
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_DISABLE_COMPILE_CACHE=1

python3 -m vllm.entrypoints.cli.main serve "$MODEL" \
  --served-model-name minicpm --host 127.0.0.1 --port 9031 \
  --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 131072 \
  --gpu-memory-utilization 0.85 --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

The MiniCPM5 optimization is restricted to supported BF16 source checkpoints,
TP1 and PP1. It selects online W8A8 and dense K8V4 automatically. Sparse64 and
the dual-entry batch example were not part of this full 0.32 validation.

## Compatibility behavior

- K8V4 uses the 0.32 opaque-state specification. Each physical page contains
  key/value payload and packed scales, so native page moves and prefix reuse
  preserve the entire state. View binding respects offsets/strides and never
  resets cached scales.
- Input preparation follows the new metadata and return arity. Async output
  preserves NaN diagnostics and expert-parallel fault checks.
- Iluvatar attention-output quantization fusion remains disabled because the
  legacy rewrite produced incorrect text under 0.32 compiled execution.
  Separate attention and activation quantization retain W8A8/K8V4 correctness.
- Iluvatar workers seed only their assigned GPU, while preserving CPU RNG seeds.
- Optional Qwen BF16 paged attention uses
  `VLLM_FL_ILUVATAR_PAGED_ATTENTION=1`; the eager text-only RoPE/cache-write
  fusion additionally requires `VLLM_FL_ILUVATAR_FUSED_ROPE_CACHE=1`.
  These general optimization switches default to off. The fused Qwen wrapper
  follows the tensor-returning vLLM 0.32 attention interface.

## Validation and limits

MiniCPM5-2B was tested on one BI-V150 with concurrency 64, 1024 output tokens,
prefix caching off, FULL_DECODE_ONLY, four rounds per case (discard first).
Total throughput includes input and output tokens: 10057.86 tok/s for 4K/256
requests and 9437.87 tok/s for 16K/128 requests. MATH-500 Level 3 scored 101/105
in one sampled run (temperature 1.0, top-p 0.95, maximum 32768 output tokens).
Earlier eager/PIECEWISE and prefix-reuse checks also passed.

Qwen3.6-27B and Qwen3.6-35B-A3B were tested with BF16 TP4 eager text services:
original attention, paged attention, and paged plus RoPE/cache fusion. All six
configurations passed 24/24 arithmetic/retrieval smoke cases. Separate eager
and FULL_DECODE_ONLY text/image service Gates passed 104/104 requests.
These smoke/Gate checks do not establish broad numerical equivalence.

Results are workload-specific. MiniCPM throughput is below the supplied older
0.24 report; CoreX and FlagTree versions also changed. On 35B, the mixed-load
fusion result was below paged-only, and paged-only 4K was below the original
attention. Qwen performance was one measured round after warmup.

A repeated startup on GPU3 stalled inside CoreX context creation. Changing
context-initialization order did not resolve it and was reverted. Final 27B
performance configurations were all rerun on GPU4-7; its graph Gate used
GPU12-15. No GPU or driver reset was performed. This driver wait is unresolved.

MetaX hardware, sparse64, dual-entry batch performance, speculative decoding
and TP>1 MiniCPM were not accepted by this validation. Multi-vendor CI and
upstream review remain required before merge.
