# SageAttention V1 prefill

With the FL plugin installed, enable SageAttention for decoder prefill.

```bash
VLLM_PLUGINS=fl vllm serve "$MODEL" --attention-backend sage
```

`sage` and `sage_v1` select the same implementation. For the Python API use
`LLM(model=model, attention_backend="CUSTOM", additional_config={"fl_attention": {"backend": "sage"}})`.
The CLI rejects conflicting provider settings and unsupported versions.
Scheduling, prefix caching, memory sizing and graph negotiation use vLLM defaults.

The adapter inherits KV writes, cache layout and decode from the dispatched
Triton or FL attention backend. It leaves MLA, sparse attention, vision
encoders and other backends unchanged. The startup log reports the route.
Unsupported prefill inputs warn once per reason. Kernel errors propagate.

## Operator policy

Setting `VLLM_FL_OOT_ENABLED=0` or `VLLM_FL_PREFER_ENABLED=0` keeps the
dispatched backend and skips Sage-specific GDN registration. The standalone
Sage provider uses Triton and can run independently of FlagGems.

FL installs two compatibility fixes when it enables FlagGems, including
when OOT registration alone is disabled. Setting `USE_FLAGGEMS=0` skips both.

- During scalar assignment with a boolean prefix mask, affected FlagGems
  index kernels expand the mask to a dynamic number of indices. The fix
  uses fixed-shape masked fill or selection through the active ATen
  dispatch policy. Other assignments retain their original implementation.
- Triton's HIP and CUDA graph replay v1 tuners can start warmup on a new
  stream before the caller finishes using recycled output storage.
  The FlagGems tuner waits for the caller stream before measuring a cold
  candidate. Cached launches and model graph replay skip this wait.

## Provider and memory

Import `SageAttention` from `vllm_fl.attention.sage` to use the provider
independently. Construct it with `scale`, and optionally `num_kv_heads`
and `head_size` for workspace reservation. Its call takes query, paged
key and value views, output, page table, absolute query starts, sequence
lengths and maximum query and KV lengths. The provider writes only the
specified query rows.

| Internal strategy | K handling | Extra storage |
| --- | --- | --- |
| `paged` | Quantize visible keys once per forward | INT8 keys and FP32 scales per batch row |
| `stream` | Quantize inside each query tile | No global packed K buffer |

The provider prefers paged prepacking. Both strategies use per-token, per-head symmetric INT8
QK and FP32 online softmax with right-aligned causal masking. V and KV
cache storage retain their input dtype. Approximate QK can change output
tokens. The mode names describe execution strategies, independent of the
upstream SageAttention version.

Eager Sage requires decoder prefill with CPU prefill flags, FP16/BF16,
regular GQA and head size 64/128/256. The model and actual page table
bound the context. The backend reserves temporary K and scale buffers from
vLLM's WorkspaceManager at layer initialization. Layers reuse storage
in the active microbatch slot. Each call obtains fresh views. Standalone
calls without a manager use local allocations. `SAGE_MAX_WORKSPACE_BYTES`
limits the packed payload to 256 MiB before alignment. Sage groups rows
to fit, or streams when even one row cannot fit. During graph capture,
grouping uses the model context bound and stays fixed for replay.
Other operators can grow the shared buffer beyond Sage's payload budget.

For an ordered mixed batch the native backend processes leading
single-token rows. Sage receives absolute offsets into the original
query and output for the remaining prefill rows. Speculative decoding
uses the original backend. Unsupported masks, sliding windows, ALiBi,
soft caps and context parallelism also retain the original path.

## Tile autotuning

Triton benchmarks 16, 32 and 64 tokens per K packing program. The
attention kernel searches 32×32, 32×64, 64×32 and 64×64 query/key tiles.
Each candidate uses four warps and one stage. Stream tunes
its fused forward separately. Changing the width of the softmax reduction
can change low-order output bits.

Tuning keys include the device, tensor dtypes, head geometry, page size,
batch size and power-of-two length buckets. The first call per key adds
benchmark cost. Set `TRITON_PRINT_AUTOTUNING=1` to see the selected tiles.
For FULL graphs the key uses the capture bucket and model context limit.
Warm up each graph shape before capture. A missing tuning entry during
capture raises an error. Replay keeps the captured tiles as actual
sequence lengths change. For representative standalone timings, warm up
every length bucket before starting the timer.

## Experimental FULL graphs

Full graph capture for both prefill and decode requires explicit
`cudagraph_mode="FULL"`, a compatible backend, and no speculative
decoding, context parallelism or DBO. The default combination of
piecewise prefill and full decode does not use this specialization.

For example, to capture up to 2048 tokens with two requests, add
the following options to the server command.

```bash
--max-num-seqs 2 --max-num-batched-tokens 2048 --enable-chunked-prefill \
--compilation-config '{"mode":0,"cudagraph_mode":"FULL","cudagraph_capture_sizes":[1,2,512,2048]}'
```

Include a bucket for `max_num_seqs` and cover the entire token budget.
For 2K or 4K chunks, reduce the budget and remove larger capture sizes.
Buckets through `max_num_seqs` use one causal row per scheduled token
with inherited decode. Short extensions repeat the owning page table and
advance the visible prefix one token at a time. In larger buckets the builder stages a fixed-size native decode batch.
Unused native rows have one visible token on page zero. Sage then
overwrites the temporary results for prefill tokens. Its offsets skip
the real decode prefix and it packs no keys for those rows. Staged
buffers are refreshed before replay as the split changes.
GDN uses upstream decode for the single-token bucket. For FULL buckets
from two tokens through `max_num_seqs`, its builder supplies a second
set of capture metadata for upstream decode. FL's graph wrapper warms
up and captures this variant under the same descriptor with `uniform=True`.
This adds startup time and graph memory for each eligible bucket.
The builder enables this path only when the wrapper requests the variant.
Wrappers with a separate graph runtime keep one graph per bucket.

At replay, each real request must have one token and CPU metadata must
confirm that none is prefilling. Padded rows use the upstream state
indices. Short extensions, mixed batches, missing prefill flags and
larger buckets keep fixed-address variable-length plans. This separates
two independent decode requests from a two-token chunk of one request.

## Verification

Run the graph and numerical checks on a Triton GPU with FlagGems installed.

```bash
python -m pytest -q tests/unit_tests/test_sage_config.py \
    tests/functional_tests/attention/test_sage*.py \
    tests/functional_tests/patches/test_index_put_graph.py \
    tests/unit_tests/patches/test_{index_put,flaggems_autotune}.py
```

The kernels adapt the SageAttention 1.0.6 algorithm. See the
[upstream license](../vllm_fl/attention/sage/sage_attention.py). The standalone
SageAttention package is not required.
