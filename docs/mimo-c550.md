# MiMo V2.6 Flash RL on C550

Supported path: vLLM 0.24.0, MetaX Torch 2.8, TP8, default multimodal inputs,
BF16 attention and outputs, FP8 checkpoint projections, offline per-channel
INT8 experts and per-token activations. No KV quantization or speculative decoding.
The model index, all 47 FP32 gate biases, layer IDs and rank-local W2 scales
must match. No re-sharding of W2 scales. The native mctlassEx SDK is mandatory.
A missing operation, wrong layout, or unsupported backend is a hard error before
qualification. Do not substitute a dense checkpoint.

Use the vLLM FL plugin in a dedicated process. Set FLAGGEMS_VLLM_MOE_INT8=1,
FLAGGEMS_VLLM_MOE_INT8_WEIGHTS to the prepared bank directory, FLAGCX_PATH to
the validated distribution, VLLM_MEDIA_CONNECTOR=mimo_fl_av and VLLM_PLUGINS=fl.
The application must supply isolated compiler caches.
Use these settings in the dedicated model process before loading the plugin.

```sh
export FLAGGEMS_VLLM_MIMO_ATTN_BLOCK_M=64
export FLAGGEMS_VLLM_MIMO_ATTN_BLOCK_M64_WARPS=4
export FLAGGEMS_VLLM_MIMO_ATTN_BLOCK_M_SCOPE=prefill_all
export FLAGGEMS_VLLM_MIMO_ATTN_KV_TILE=32
export FLAGGEMS_VLLM_MIMO_ATTN_KV_TILE_SCOPE=decode_only
export FLAGGEMS_VLLM_MIMO_ATTN_NUM_STAGES=1
export FLAGGEMS_VLLM_MIMO_ATTN_NUM_WARPS=2
export FLAGGEMS_VLLM_MXFP4_PACKED=1
export VLLM_FL_FLAGOS_BLACKLIST=mm_out,masked_fill,masked_fill_,empty,_safe_softmax,alias,pow.Tensor_Scalar,cat,silu
export TRITON_DISABLE_SWIZZLE=1
export TRITON_ENABLE_MACA_OPT_MOVE_DOT_OPERANDS_OUT_LOOP=1
export TRITON_ENABLE_MACA_MERGE_CONVERT_LAYOUT=1
export TRITON_ENABLE_SMEM_OFFSET_CACHE=1
export TRITON_ENABLE_BSM_INDEX_OPT=1
```

Keep alias and scalar power native during FakeTensor tracing. An incompatible
lowering can submit a device access for a tensor without storage. Keep cat
and SiLU visible to Inductor for QKV fusion and single-rounding BF16 output
in the first dense MLP. The remaining exclusions protect the existing
broadcast and reduction paths. Start a fresh worker for each model.
