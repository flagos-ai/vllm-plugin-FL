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
The application must supply isolated compiler caches. Preserve the
mm_out, masked_fill, masked_fill_, empty and _safe_softmax exclusions until
the long reduction and broadcast paths pass the corresponding device tests.
See the release manifest for the required compiler settings. Use a fresh
worker for each model. Multi-model hot swapping is outside this contract.
