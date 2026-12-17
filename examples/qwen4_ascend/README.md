# Qwen4-35B-A3B W8A8 on Ascend 910C

This example targets vLLM 0.32.0, Transformers 5.17.0, torch and torch_npu
2.10.0, and CANN 9.0.0. It uses the Transformers Qwen4-Exp text decoder
and the FL Ascend grouped MoE kernel. The initial scope is eager, single
sequence text generation on one 64 GiB device. Reserve at least 48 GiB of
free host memory for the CPU n-gram embedding and shard staging.

## Export

In an Ascend 0.32.0 development image with the FL dependencies installed,
install this branch from the plugin root with
`python -m pip install -e . --no-deps --no-build-isolation`.
Leave `VLLM_VENDOR` unset during installation. The Ascend plugin uses
the empty vLLM wheel. [vLLM 0.32.0](https://github.com/vllm-project/vllm/blob/v0.32.0/requirements/common.txt)
requires Transformers >=5.16.1 and <5.20.0. This plugin maps the released
Qwen4 MoE config to the Qwen4-Exp text decoder within that range.

Use the original [Qwen4-35B-A3B](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B)
checkpoint with all 33 shards and the tokenizer-compat directory.
Run in a tmux session from the plugin root with a free NPU visible as npu:0.

```bash
git clone https://github.com/flagos-ai/FlagOS-Compressor.git
git -C FlagOS-Compressor checkout 56c12eb5ced93a076ff9838f285398b1dc8fb14c
export PYTHONPATH="$PWD/FlagOS-Compressor/src:${PYTHONPATH:-}"
bash examples/qwen4_ascend/quantize.sh /models/Qwen4-35B-A3B /models/Qwen4-35B-A3B-W8A8
```

The recipe selects attention projections, shared experts and routed experts
in the 40 decoder layers. It preserves the vision tower, MTP, embeddings,
router, indexer and output head. Expect 31,030 INT8 matrices with FP32
per-output-channel scales. Token activations are quantized dynamically.
Use the embedded compressed-tensors configuration. This example does not
consume ModelSlim checkpoints.

## Serve a short text request

Use a separate tmux session in the same environment. Select one idle chip
with `ASCEND_RT_VISIBLE_DEVICES` before starting the process. For a
container that already exposes a single logical chip, keep its existing
device selection.

```bash
export GEMS_VENDOR=ascend VLLM_FL_PLATFORM=ascend VLLM_PLUGINS=fl
export VLLM_USE_V2_MODEL_RUNNER=0 USE_FLAGGEMS=0
export VLLM_ENABLE_V1_MULTIPROCESSING=0
unset VLLM_FL_PREFER_ENABLED
root=/models/Qwen4-35B-A3B-W8A8
vllm serve "$root" --tokenizer "$root/tokenizer-compat" \
    --served-model-name qwen4-int8 --host 127.0.0.1 --port 8122 \
    --max-model-len 128 --max-num-batched-tokens 128 --max-num-seqs 1 \
    --enforce-eager --no-enable-prefix-caching --dtype bfloat16 \
    --generation-config vllm
```

In another shell on the same host or inside the same container, run

```bash
curl -fsS http://127.0.0.1:8122/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen4-int8","temperature":0,"max_tokens":12,
         "messages":[{"role":"user","content":"What is 7 times 6? Output only digits."}],
         "chat_template_kwargs":{"enable_thinking":false}}'
```

Check for HTTP 200 and `42` in the assistant message. Stop the server
with Ctrl+C. This is a correctness smoke test for short prompts.

## Limits and troubleshooting

- The model holds one Transformers cache and resets it at position zero.
  Use one active sequence, eager mode, TP=PP=1 and no prefix caching
  or speculative decoding. The tested context limit is 128 tokens.
  Image, video and MTP weights are excluded from inference.
- Keep the vendor patches enabled. Setting `VLLM_FL_PREFER_ENABLED=false`
  can select the Triton top-k/top-p sampler, which failed to compile
  on the tested 910C stack. `USE_FLAGGEMS=0` disables global operator
  replacement while preserving the Ascend sampler patch.
- The PLE table stays on the host. Dynamic W8A8 linear and grouped MoE
  matmuls run on the NPU. The decoder can use PyTorch reference kernels
  for causal convolution and gated delta updates. This limits throughput.
- If the model type is unknown, confirm the plugin entry point is installed,
  the environment selects Ascend and the model contains `qwen4_moe`.
  Use the original config. The tokenizer-compat directory avoids loading
  checkpoint Python code.
