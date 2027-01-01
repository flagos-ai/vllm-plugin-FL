# DeepSeek V4.1 Flash 1017 on MetaX C550

Use this example with two servers, each with eight C550 GPUs, compatible host drivers and a working MCCL interconnect. The servers form one vLLM service. Each server handles a data-parallel rank with its own tensor-parallel group of eight GPUs. Keep both nodes on the same code and weight versions.

## Model and runtime

Use the [Eco-Tech 1017 checkpoint](https://modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8) with its original configuration, ModelSlim tensor description, index, tokenizer and vision assets. Keep the files together on each host. The example uses W8A8 linear layers, packed W4A8 routed experts, an INT8 Engram table on the host, BF16 floating-point layers, and the original three-layer DSpark drafter. MLA uses the separate `fp8_ds_mla` cache format with BF16 attention. The launcher does not requantize weights.

Install the MetaX build of PyTorch 2.10.0, MACA SDK 3.10.1.11, FlagTree, the native MetaX attention, expert and mHC libraries, and the vLLM 0.32.0 Python environment on each host. The C550 driver used with this environment is 3.100.1. Use a trusted environment with the required devices, pinned memory, shared memory and RDMA access. The linked source revisions supply the matching vLLM APIs and operator implementations.

| Dependency | Required source | Purpose |
| --- | --- | --- |
| vLLM | [923cc221](https://github.com/cshujie131-bot/vllm/commit/923cc22121a45efddc102bc610ae441736bb111b) | DSpark resampling, local adaptive verification and native V2 scheduler |
| FlagGems | [603534d6](https://github.com/cshujie131-bot/FlagGems/commit/603534d6aec0a7fccfaf1bf12aba78cabef585db) | Composite Hadamard transform and C550 layout kernels |
| FlagGems-vllm | [14d72b20](https://github.com/cshujie131-bot/FlagGems-vllm/commit/14d72b205285e4b08a40404d6f24032858973d40) | Engram, sparse MLA, grouped W4A8 projections and routing |

From the plugin checkout, use an environment containing the pinned dependencies. With source checkouts, set `SOURCE_ROOT` to the directory containing `vllm-plugin-FL`, `FlagGems` and `FlagGems-vllm`. Install the matching native vLLM runtime separately. The plugin registers the MetaX backend through its Python entry points.

```bash
unset VLLM_VENDOR
python -m pip install --no-deps --no-build-isolation .
```

## Start the service

Set these environment variables on each host. Use the same routable master address and ports on both hosts. Rank 0 runs the HTTP server. Rank 1 uses the headless entry point.

| Variable | Value |
| --- | --- |
| `MODEL_PATH` | Directory of the original checkpoint on this host |
| `MASTER_ADDR` | Address of the rank 0 host |
| `NODE_RANK` | `0` on the HTTP host, `1` on the peer |
| `NODE_IP`, `DIST_IFACE` | This host's address and network interface |
| `MCCL_IB_HCA`, `MCCL_IB_GID_INDEX` | Optional RDMA device list and GID index matching the local fabric |
| `MASTER_PORT`, `DP_PORT` | Optional bootstrap and data-parallel RPC ports, default 29933 and 29931 |

Run the [launcher](../../examples/deepseek_v41/serve_metax.sh) on both nodes. Launch rank 0 first. The [scheduler settings](../../examples/deepseek_v41/metax_dp2.yaml), [model options](../../examples/deepseek_v41/model_options.json) and [per-layer pairing](../../examples/deepseek_v41/node-plan.json) must agree on both hosts.

```bash
export MODEL_PATH MASTER_ADDR NODE_RANK NODE_IP DIST_IFACE
bash examples/deepseek_v41/serve_metax.sh
```

Wait for model loading and graph capture on both nodes. In another terminal on rank 0, check the default loopback endpoint.

```bash
api=http://127.0.0.1:18317
curl -fsS "$api/health"
curl -fsS "$api/v1/models"
curl -fsS "$api/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"dsv41-flash-eco-metax","messages":[{"role":"user","content":"What is 17 + 25?"}],"chat_template_kwargs":{"thinking":false},"temperature":0,"max_tokens":64}'
```

For image prompts, pass an ordered list of `image_url` and `text` parts as the user message content. The native image processor normalizes RGB values before the vision tower. The `deepseek_v4` parser separates reasoning from the final answer.

## Execution and supported scope

- Admit requests with at most 66,560 tokens including the declared output. The model advertises a longer context than this serving profile allocates for the indexer. Use a combined input and output check at the API boundary.
- Keep TP8, DP2, PP1 and linear EP16 ownership. Each GPU owns 24 experts at load time and receives another 24 from its peer. The two domains can then compute all 384 experts locally. Dynamic expert migration and arbitrary placement tables are outside this configuration.
- Large prefill steps distribute query rows across TP8 and retain local KV. Short and long index paths are selected from the prompt and context bounds. A compact score must be mapped back to its original logical position before reading KV.
- Each DP admits up to 32 requests. The asynchronous scheduler aligns prefill opportunities every three steps while decoding. An idle domain may start its next wave immediately. Pure decode uses one probabilistic DSpark draft token with adaptive verification.
- A local expert graph can run only when the EP group agrees. Mixed short and long requests retain their respective index paths and fall back to the common communication schedule when necessary.
- The launcher appends `linear`, `bmm`, `mm`, `full` and `addmm` to the FlagGems exclusions for this service. Native BF16 projections and allocation avoid per-shape tuning, and native `addmm` avoids long cold tuning during image encoding. Other operators retain the configured dispatch policy.
