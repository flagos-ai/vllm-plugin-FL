#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
: "${MODEL_PATH:?Set MODEL_PATH to the original checkpoint directory}"
: "${MASTER_ADDR:?}" "${NODE_RANK:?}" "${NODE_IP:?}" "${DIST_IFACE:?}"

case "$NODE_RANK" in
  0) frontend=(--api-server-count 1 --host "${SERVER_HOST:-127.0.0.1}" --port "${SERVER_PORT:-18317}") ;;
  1) frontend=(--headless) ;;
  *) echo "NODE_RANK must be 0 or 1" >&2; exit 2 ;;
esac

if [[ -n "${SOURCE_ROOT:-}" ]]; then
  export PYTHONPATH="$SOURCE_ROOT/vllm-plugin-FL:$SOURCE_ROOT/FlagGems-vllm/src:$SOURCE_ROOT/FlagGems/src${PYTHONPATH:+:$PYTHONPATH}"
fi
export GEMS_VENDOR=metax VLLM_PLUGINS=fl VLLM_USE_V2_MODEL_RUNNER=1 USE_FLAGTUNE=0 VLLM_FL_STRICT=1
# This launcher is scoped to the 64-head C550 TP8 deployment.
export VLLM_FL_METAX_V41_TUNING_PROFILE=dp2_64k
export VLLM_FL_METAX_V41_DEEPEP_HT=1 VLLM_FL_METAX_V41_DEEPEP_GROUPED=1
export VLLM_FL_METAX_V41_PACKED_DECODE_AG=1
# Native BF16 projections and allocation avoid retuning dynamic rows.
# Stay on vendor addmm for the image tower until the cold shape cost is bounded.
export VLLM_FL_FLAGOS_BLACKLIST_APPEND="${VLLM_FL_FLAGOS_BLACKLIST_APPEND:+$VLLM_FL_FLAGOS_BLACKLIST_APPEND,}linear,bmm,mm,full,addmm"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-3600}"
export MCCL_MIN_NCHANNELS=16 MCCL_MAX_NCHANNELS=16
export NCCL_MIN_NCHANNELS="$MCCL_MIN_NCHANNELS" NCCL_MAX_NCHANNELS="$MCCL_MAX_NCHANNELS"
if [[ -n "${MCCL_IB_HCA:-}" ]]; then
  export NCCL_IB_HCA="$MCCL_IB_HCA"
fi
if [[ -n "${MCCL_IB_GID_INDEX:-}" ]]; then
  export NCCL_IB_GID_INDEX="$MCCL_IB_GID_INDEX"
fi
export VLLM_HOST_IP="$NODE_IP" OMP_NUM_THREADS=4
export MCCL_SOCKET_IFNAME="$DIST_IFACE" NCCL_SOCKET_IFNAME="$DIST_IFACE" GLOO_SOCKET_IFNAME="$DIST_IFACE"
# MCCL uses DIST_IFACE for bootstrap and the selected transport for payloads.
export MCCL_NET="${MCCL_NET:-IB}"
export NCCL_NET="$MCCL_NET"
case "$MCCL_NET" in
  IB) export MCCL_IB_DISABLE=0 NCCL_IB_DISABLE=0 ;;
  Socket) export MCCL_IB_DISABLE=1 NCCL_IB_DISABLE=1 ;;
esac
export MCCL_GRAPH_MIXING_SUPPORT=0 VLLM_DISABLE_SHARED_EXPERTS_STREAM=1
unset MCCL_P2P_DISABLE NCCL_P2P_DISABLE MCCL_BUFFSIZE NCCL_BUFFSIZE NCCL_GRAPH_MIXING_SUPPORT
export VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN="${VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN:-16384}" VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-7200}"

example_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
options=$("${VLLM_PYTHON:-python3}" - "$example_dir" <<'PYTHON'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
options = json.loads((root / "model_options.json").read_text())
options["deepseek_v41_node_expert_plan"] = str(root / "node-plan.json")
print(json.dumps(options))
PYTHON
)
exec "${VLLM_PYTHON:-python3}" -m vllm.entrypoints.cli.main serve "$MODEL_PATH" \
  --config "$example_dir/metax_dp2.yaml" \
  --additional-config "$options" \
  --node-rank "$NODE_RANK" \
  --data-parallel-address "$MASTER_ADDR" --data-parallel-rpc-port "${DP_PORT:-29931}" \
  --master-addr "$MASTER_ADDR" --master-port "${MASTER_PORT:-29933}" "${frontend[@]}" "$@"
