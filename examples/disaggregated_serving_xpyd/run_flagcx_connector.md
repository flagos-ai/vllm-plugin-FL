<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

# FlagCX Connector Disaggregated Serving (1P1D)

This example describes a two-node **FlagCXConnector** setup for development.
The NVIDIA 0.36 validation covers single-node KV transfer with matching
parallelism. Two-node GPU memory registration failed with
`ibv_reg_mr_iova2: Bad address`. Multi-node and asymmetric TP/DCP KV transfer
remain unsupported in this revision. NCCL collective tests do not exercise
the connector.

On a receive error the connector drains all peer replies and reports the
request in both `finished_recving` and `failed_recving`. On the producer,
`finished_sending` releases cached blocks after completion or expiration.
Use transfer and expiration counters to distinguish the outcomes.

## Prerequisites

Use two RDMA-connected NVIDIA nodes, the same model and the same plugin
revision on both nodes. The example uses eight GPUs on each node. Adjust
the network interfaces, HCAs, GID index and parallelism for your cluster.
Set `MODEL_DIR` to the trusted local checkpoint on each node.

## 1. Install the same checkout on both nodes

Start a shell in the [NVIDIA CI image](../../docs/usage/nvidia.md#test-a-local-checkout)
on each node with the GPUs, RDMA devices, model directory and repository
mounted. The published serving wheel predates this connector update.
Run these commands at the repository root inside each container.

```bash
export FLAGCX_PATH=/opt/fl-runtime/flagcx
export VLLM_PLUGINS=fl
bash .github/scripts/nvidia/setup.sh
git rev-parse HEAD
python3 -m pip show vllm-plugin-fl
```

## 2. Check KV transfer support

The 0.36 connector shares the communicator's FlagCX bindings. It uses
`FLAGCX_LIB_PATH` if set, then the wheel library, then a source build at
`$FLAGCX_PATH/build/lib/libflagcx.so`. On the pinned image, use the
wheel's `api.py` and `lib/libflagcx.so` together. Check both nodes.

```bash
python3 - <<'PY'
import ctypes
import os
from pathlib import Path
import torch

root = Path(os.environ["FLAGCX_PATH"])
assert (root / "api.py").is_file()
lib = ctypes.CDLL(os.environ.get("FLAGCX_LIB_PATH") or str(root / "lib/libflagcx.so"))
for suffix in ("EngineCreate", "Register", "BatchWriteSync", "GetConn", "StartServer"):
    getattr(lib, "flagcxP2pRpc" + suffix)
PY
python3 -m pytest -q tests/unit_tests/worker/test_nvidia_flagcx_kv.py
```

The test uses the native vLLM connector factory and CUDA KV allocator.
It checks the transfer plan against full and sliding-window pages with
padding and a local-only group. It copies the selected bytes locally with
a mocked transport. Verify real RDMA transfers with the two servers below.

## 3. Start the Prefill Instance

On the **Prefill node**, start the server in the prepared environment.

```bash
# ---- Network / RDMA settings (adjust to your cluster) ----
export NCCL_SOCKET_IFNAME=bond0
export GLOO_SOCKET_IFNAME=bond0
export NCCL_DEBUG=version
export NCCL_IB_HCA==mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7
export NCCL_NVLS_ENABLE=0
export NCCL_IB_GID_INDEX=3

# ---- FlagCX settings ----
export FLAGCX_USE_HETERO_COMM=1

# ---- vLLM settings ----
export VLLM_RPC_TIMEOUT=600000
export VLLM_ENGINE_ITERATION_TIMEOUT_S=600
export VLLM_PLUGINS=fl

vllm serve "${MODEL_DIR:?Set MODEL_DIR}" \
    --host 0.0.0.0 \
    --port 20001 \
    --tensor-parallel-size 8 \
    --seed 1024 \
    --max-model-len 40960 \
    --served-model-name base_model \
    --max-num-batched-tokens 65536 \
    --max-num-seqs 256 \
    --trust-remote-code \
    --gpu-memory-utilization 0.8 \
    --kv-transfer-config \
    '{"kv_connector":"FlagCXConnector","kv_role":"kv_producer"}'
```

## 4. Start the Decode Instance

On the **Decode node**, start the server in the prepared environment.

```bash
# ---- Network / RDMA settings (same as Prefill) ----
export NCCL_SOCKET_IFNAME=bond0
export GLOO_SOCKET_IFNAME=bond0
export NCCL_DEBUG=version
export NCCL_IB_HCA==mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7
export NCCL_NVLS_ENABLE=0
export NCCL_IB_GID_INDEX=3

# ---- FlagCX settings ----
export FLAGCX_USE_HETERO_COMM=1

# ---- vLLM settings ----
export VLLM_RPC_TIMEOUT=600000
export VLLM_ENGINE_ITERATION_TIMEOUT_S=600
export VLLM_PLUGINS=fl

vllm serve "${MODEL_DIR:?Set MODEL_DIR}" \
    --host 0.0.0.0 \
    --port 20002 \
    --tensor-parallel-size 8 \
    --seed 1024 \
    --max-model-len 40960 \
    --served-model-name base_model \
    --max-num-batched-tokens 65536 \
    --max-num-seqs 256 \
    --trust-remote-code \
    --gpu-memory-utilization 0.8 \
    --kv-transfer-config \
    '{"kv_connector":"FlagCXConnector","kv_role":"kv_consumer"}'
```

## 5. Start the Router

The router is a FastAPI proxy that coordinates Prefill and Decode instances. Run it on **any** node that can reach both:

```bash
cd examples/disaggregated_serving_xpyd

python3 router.py \
  --host 0.0.0.0 \
  --port 8000 \
  --prefill "http://${PREFILL_HOST:?Set PREFILL_HOST}:20001" 8998 \
  --decode "http://${DECODE_HOST:?Set DECODE_HOST}:20002"
```

- The second argument after the Prefill URL is the **ZMQ side-channel base port** (`FLAGCX_BOOTSTRAP_PORT`, default `8998`).
- You can specify multiple `--prefill` / `--decode` for xPyD topologies.

## 6. Send Requests

```bash
curl -s http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "base_model",
    "prompt": "Hello, world!",
    "max_tokens": 64
  }'
```

Before benchmarking, check transfer completion on both ranks and confirm
a nonzero transfer size on the producer. Repeat with a prompt spanning
multiple KV blocks, use greedy decoding and compare tokens with the
same model served without KV transfer. Check for timeouts and leaked
registrations on shutdown. A working TP collective alone cannot verify
these transfers.

## 7. Benchmarking

```bash
vllm bench serve \
  --base-url "http://${ROUTER_HOST:?Set ROUTER_HOST}:8000" \
  --endpoint /v1/completions \
  --model "${MODEL_DIR:?Set MODEL_DIR}" \
  --served-model-name base_model \
  --dataset-name random \
  --random-input-len 1024 \
  --random-output-len 1024 \
  --request-rate 70 \
  --num-prompts 350 \
  --percentile-metrics ttft,tpot,itl,e2el \
  --metric-percentiles 50,90,99
```
