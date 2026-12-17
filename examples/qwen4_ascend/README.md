# Qwen4-35B-A3B W8A8 on Ascend 910C

This example targets vLLM 0.32.0, Transformers 5.17.0, torch and torch_npu
2.10.0, and CANN 9.0.0. It uses the Transformers Qwen4-Exp text decoder
and the FL Ascend grouped MoE kernel. The initial scope is eager, single
sequence text generation on one 64 GiB device. Reserve at least 48 GiB of
free host memory for the CPU n-gram embedding and shard staging.

## Export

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

## Verification status

Full export, structural validation, and direct text decoder smoke tests
passed on 910C. vLLM engine integration is under verification.
