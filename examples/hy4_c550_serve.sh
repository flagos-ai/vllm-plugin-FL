#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    cat <<'EOF'
Usage: bash examples/hy4_c550_serve.sh [--dry-run]
--dry-run prints the command without reading weights or importing vLLM.
Run on both MetaX C550 hosts with eight accelerators each.
Set MODEL_DIR to the local HY4-Preview W8A8 checkpoint, NODE_RANK to 0 or 1,
NODE_IP to this host's address, and MASTER_ADDR to rank 0's address.
Collectives use RDMA on SOCKET_IFNAME (default inbond1). Set NET_TRANSPORT=tcp
to fall back to TCP, or SOCKET_IFNAME=auto to leave the interface variables
unset. Optional overrides: PORT (8000), MASTER_PORT (29574),
HY4_PROFILE (eager, compact915 or compact915-final), MAX_MODEL_LEN and GPU_MEMORY_UTILIZATION.
The eager profile defaults to 4096 and 0.90. compact915 uses TP8/PP2,
FULL_DECODE_ONLY Graphs and defaults to 66560 and 0.915.
compact915-final additionally enables the HY4 C550 kernels in this checkout.
For tracing only, set HY4_TRACE_DIR to a fresh directory on each host.
HY4_TRACE_GRAPHS=current (default) or reference selects nine or eight sizes.
EOF
    exit 0
fi

: "${MODEL_DIR:?Set MODEL_DIR to the HY4-Preview W8A8 checkpoint directory}"
: "${NODE_RANK:?Set NODE_RANK to 0 or 1}"
: "${NODE_IP:?Set NODE_IP to the local host address}"
: "${MASTER_ADDR:?Set MASTER_ADDR to the rank 0 address}"

dry=0
if [[ $# -eq 1 && $1 == --dry-run ]]; then
    dry=1
elif (( $# )); then
    echo "Expected --help, --dry-run or no arguments" >&2
    exit 2
fi
case "$NODE_RANK" in
    0) set -- ;;
    1) set -- --headless ;;
    *) echo "NODE_RANK must be 0 or 1" >&2; exit 2 ;;
esac
if [[ $dry == 0 && ! -r "$MODEL_DIR/config.json" ]]; then
    echo "Missing readable config.json in MODEL_DIR" >&2
    exit 2
fi

# Load this checkout ahead of any previously installed plugin.
root=$(cd "$(dirname "$0")/.." && pwd -P)
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
unset VLLM_FL_HY4_FINAL
export GEMS_VENDOR=metax VLLM_PLUGINS=fl VLLM_HOST_IP="$NODE_IP"

SOCKET_IFNAME="${SOCKET_IFNAME:-inbond1}"
if [[ "$SOCKET_IFNAME" != auto ]]; then
    export MCCL_SOCKET_IFNAME="$SOCKET_IFNAME"
    export NCCL_SOCKET_IFNAME="$SOCKET_IFNAME"
    export GLOO_SOCKET_IFNAME="$SOCKET_IFNAME"
fi

# RDMA is the validated transport for a 16-way group across two C550 nodes.
# Forcing TCP raised ncclRemoteError on an ALLREDUCE during decode.
case "${NET_TRANSPORT:-rdma}" in
    rdma) export NCCL_IB_DISABLE=0 MCCL_IB_DISABLE=0 ;;
    tcp) export NCCL_IB_DISABLE=1 MCCL_IB_DISABLE=1 ;;
    *) echo "NET_TRANSPORT must be rdma or tcp" >&2; exit 2 ;;
esac
if [[ -n ${HY4_TRACE_GRAPHS:-} && ( -z ${HY4_TRACE_DIR:-} || ${HY4_PROFILE:-} != compact915-final ) ]]; then
    echo 'HY4_TRACE_GRAPHS is only supported for compact915-final traces' >&2
    exit 2
fi
case "${HY4_PROFILE:-eager}" in
    eager)
        # The baseline uses vLLM's Triton INT8 linear.
        unset VLLM_FL_HY4_COMPACT915
        export VLLM_FL_FLAGOS_BLACKLIST_APPEND="${VLLM_FL_FLAGOS_BLACKLIST_APPEND:+${VLLM_FL_FLAGOS_BLACKLIST_APPEND},}w8a8_dynamic_per_token_linear"
        set -- --tensor-parallel-size 16 --pipeline-parallel-size 1 \
            --kv-cache-dtype bfloat16 --max-model-len "${MAX_MODEL_LEN:-4096}" \
            --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.90}" \
            --enforce-eager "$@"
        ;;
    compact915|compact915-final)
        graph_sizes='[1,2,4,8,16,19,32,64]'
        if [[ $HY4_PROFILE == compact915-final ]]; then
            # PP2 splits 33 resident decodes into 17 and 16. Capture both
            # sizes exactly instead of padding every other step to 19.
            case "${HY4_TRACE_GRAPHS:-current}" in
                current) graph_sizes='[1,2,4,8,16,17,19,32,64]' ;;
                reference) ;;  # Trace only. Keep the Final kernels and original eight graph sizes.
                *) echo 'Expected current or reference for HY4_TRACE_GRAPHS' >&2; exit 2 ;;
            esac
            export VLLM_FL_HY4_FINAL=1
            export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
            export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
            export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
        fi
        export VLLM_FL_HY4_COMPACT915=1 VLLM_PP_LAYER_PARTITION=39,39
        export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_BREAKABLE_CUDAGRAPH=0
        export TORCH_COMPILE_DISABLE=1
        export MCCL_SOCKET_FAMILY="${MCCL_SOCKET_FAMILY:-AF_INET}"
        export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"
        export FLAGGEMS_FLASHMLA_SPARSE_TLE=0 FLAGGEMS_METAX_TLE=0
        export FLAGCX_USE_HETERO_COMM="${FLAGCX_USE_HETERO_COMM:-1}"
        export FLAGCX_UNIRUNNER_ALGO="${FLAGCX_UNIRUNNER_ALGO:-8}"
        set -- --tensor-parallel-size 8 --pipeline-parallel-size 2 \
            --kv-cache-dtype auto --max-model-len "${MAX_MODEL_LEN:-66560}" \
            --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.915}" \
            --watermark 0.20 --async-scheduling \
            --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":'"$graph_sizes"'}' \
            "$@"
        if [[ -r "$MODEL_DIR/chat_template.jinja" ]]; then
            set -- --chat-template "$MODEL_DIR/chat_template.jinja" "$@"
        fi
        ;;
    *) echo "HY4_PROFILE must be eager, compact915 or compact915-final" >&2; exit 2 ;;
esac

set -- vllm serve "$MODEL_DIR" --served-model-name hy4-preview \
    --host 0.0.0.0 --port "${PORT:-8000}" \
    --distributed-executor-backend mp --nnodes 2 --node-rank "$NODE_RANK" \
    --master-addr "$MASTER_ADDR" --master-port "${MASTER_PORT:-29574}" \
    --enable-expert-parallel --enable-ep-weight-filter \
    --all2all-backend allgather_reducescatter --load-format hy4_safetensors \
    --dtype bfloat16 \
    --max-num-batched-tokens 2048 --max-num-seqs 64 --enable-chunked-prefill \
    --no-enable-prefix-caching --disable-custom-all-reduce --seed 1 \
    "$@"

if [[ -n ${HY4_TRACE_DIR:-} && ${HY4_PROFILE:-} == compact915-final ]]; then
    trace=$(python -c 'import json,os; print(json.dumps(dict(profiler="torch",
        torch_profiler_dir=os.environ["HY4_TRACE_DIR"],torch_profiler_record_shapes=True,
        torch_profiler_use_gzip=False,torch_profiler_with_stack=False,torch_profiler_with_memory=False,
        torch_profiler_dump_cuda_time_total=False,ignore_frontend=True,max_iterations=0)))')
    set -- "$@" --profiler-config "$trace"
    if (( !dry )); then
        python -B - "$HY4_TRACE_DIR" "$NODE_RANK" "${HY4_TRACE_GRAPHS:-current}" "$graph_sizes" <<'PY'
import json, sys
from pathlib import Path
folder, rank, graphs, sizes = sys.argv[1:]
root = Path(folder)
root.mkdir(parents=True, exist_ok=True)
with (root / "trace-settings.json").open("x") as f:
    json.dump(dict(rank=int(rank), graphs=graphs, sizes=json.loads(sizes)), f)
    f.write("\n")
PY
    fi
fi
if (( dry )); then
    printf 'HY4_PROFILE=%q NODE_RANK=%q VLLM_FL_HY4_FINAL=%q\n' "${HY4_PROFILE:-eager}" "$NODE_RANK" "${VLLM_FL_HY4_FINAL:-0}"
    printf '%q ' "$@"
    printf '\n'
    exit 0
fi
exec "$@"
