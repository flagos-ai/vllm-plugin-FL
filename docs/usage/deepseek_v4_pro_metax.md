# DeepSeek-V4-Pro W8A8 on four MetaX C550 nodes

This experimental example uses four pipeline stages with eight tensor-parallel
ranks each. Rank 0 serves the OpenAI API. Ranks 1–3 run headless. The example
targets the `0.4.0-dev` plugin branch and the native MetaX vLLM 0.28 V1 runner.

## Runtime

Each node needs eight visible C550 cards, enough shared memory for the eight
workers, host-to-host MCCL connectivity and the native MACA driver. The
[general MetaX guide](metax.md) describes the device setup. Its empty vLLM
wheel alone lacks the native DeepSeek-V4 model used here.

The target environment is Python 3.12, MACA 3.8.2, PyTorch 2.10 and MetaX
vLLM 0.28.0 with `vllm_metax.models.deepseek_v4.metax.model` and the vendor
W8A8, TileLang and sparse attention kernels. The corresponding vendor image
tag is `cr.metax-tech.com/public-ai-release/maca/vllm-metax:0.28.0-maca.ai3.8.2.401-torch2.10-py312-ubuntu22.04-amd64`.
Use the matched driver and userspace stack. The adapter keeps the native
INT8 linear and expert providers.

Mount the checkout and a complete `metax-tech/DeepSeek-V4-Pro-0813-W8A8`
directory in each runtime. Select the eight cards and configure any required
RDMA interfaces outside the example. Use a private network for rendezvous and
worker traffic. Install from the checkout root on **each** node:

```bash
python -m pip install --no-build-isolation --no-deps -e .
```

## Start the service

Set `MODEL_DIR` to the mounted checkpoint directory, `MASTER_ADDR` to the
address of rank 0, `NODE_IP` to this node's reachable address and `NODE_RANK`
to a unique integer from 0 through 3. Use the same TCP master port, checkpoint
revision and profile on every node. First inspect the plan without importing
accelerator libraries:

```bash
args=(--model "$MODEL_DIR" --master-addr "$MASTER_ADDR"
      --node-ip "$NODE_IP" --node-rank "$NODE_RANK" --profile short)
python examples/deepseek_v4_pro_metax.py "${args[@]}" --dry-run
```

Start the following command in parallel on all four nodes, in the same shells:

```bash
python examples/deepseek_v4_pro_metax.py "${args[@]}"
```

The launcher checks the compressed-tensors groups in `config.json`. The MetaX
export uses `compression_config` for its per-channel INT8 weights and dynamic
per-token INT8 activations. Exports with `quantization_config` are also
accepted. vLLM infers quantization from the checkpoint. The launcher never
loads the training YAML. It checks tokenizer presence, all indexed shards and
installed plugin entry points before starting `vllm serve`. The checks cannot detect corrupt shard
contents. Optional arguments:

- `--interface` selects the local socket interface for Gloo, MCCL and NCCL.
  Existing HCA and GID selections are inherited.
- `--master-port` defaults to 29500. The HTTP server binds to `localhost`
  on port 8000. Use `--host` and `--port` to change that endpoint.
- `--max-num-seqs` bounds concurrent sequences (default 16, range 1–64).
  It applies to both prefill and decode. Available KV memory can reduce
  effective concurrency.
- `--trust-remote-code` is opt-in. Only enable it for reviewed checkpoint code.

| Profile | Max context including output | KV allocation per device |
|---|---:|---|
| `short` | 8192 | Automatic |
| `mid` | 17408 | Automatic |
| `long` | 66560 | 4 GiB |

These are capacity settings. Start with `short` and one request. Check available
cache blocks before trying longer prompts. The one-token prefill limit avoids
multi-token sparse-prefill kernels and makes long inputs particularly slow.

## Verify the deployment

Wait for rank 0 to log `DeepseekV4ProFLForCausalLM` as the resolved architecture.
Then run on rank 0 with the default HTTP endpoint:

```bash
curl -fsS http://localhost:8000/v1/models
curl -fsS http://localhost:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4-pro","prompt":"The capital of France is","temperature":0,"max_tokens":16}'
```

Check that the model list includes `deepseek-v4-pro`, that the response has
nonempty generated text and that the completion token count is positive.
Stop all four processes before switching profiles.

## Execution boundaries

The example selects `metax` and `fl_deepseek_v4_pro` in `VLLM_PLUGINS`,
then adds the installed general plugins from `vllm_metax` to retain native
model and out-of-tree kernel registration. MetaX provides the platform. The FL general plugin registers a separate architecture alias
and the launcher explicitly selects the DeepSeek-V4 tokenizer. The original
checkpoint stays unchanged. Omitting the allowlist leaves the adapter inactive.

On PP stage 0, the adapter expands token embeddings from `[T, 7168]` to a
contiguous `[T, 4, 7168]` tensor. This selects the existing multi-stream mHC
path instead of the two-dimensional broadcast reduction, where 64-way
splitting produces 112-column segments with a partial tile. Later stages
receive the existing multi-stream tensor directly. This trades an extra
materialization for a simpler reduction layout.

The launcher uses eager execution, synchronous scheduling, BF16 KV with
256-token blocks, no prefix cache and no speculative decoding. It does not
include custom sparse-index handling, graph capture, pipeline transport
changes or a decode-only quota. The four-node run, numerical parity, long
contexts and performance still require device validation. Compare greedy
token IDs to a trusted reference at short and compressed-attention lengths
before relying on the outputs.

Run the offline checks from the checkout root:

```bash
python -m unittest discover -s tests/unit_tests/models -p test_deepseek_v4_pro_metax.py -v
```
