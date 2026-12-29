#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
# Run in the same base container as install.sh, without a Docker socket.
set -euo pipefail
if [[ ${1:-} == --help ]]; then
    echo 'NODE_RANK=0..3 NODE_IP=... MASTER_ADDR=... IFACE=... ROCE_HCA=... bash launch.sh'
    echo 'Optional: PROFILE=short|mid|long GID_INDEX=3 PORT=8000 MASTER_PORT=29500'
    echo 'RUN_DIR=/absolute/new-output [--trace-dir /absolute/new-trace] [--dry-run]'
    exit 0
fi
: "${NODE_RANK:?Select one pipeline stage (0..3)}" "${NODE_IP:?Local IPv4}"
: "${MASTER_ADDR:?IPv4 of stage 0}" "${IFACE:?Local network interface}"
: "${ROCE_HCA:?Local comma-separated RoCE devices}"
cd "$(dirname "$0")/../.."
export PATH="/opt/conda/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export PYTHONPATH=/opt/k7b-src/FlagGems/src:/opt/k7b-src/FlagGems-vllm/src
# Honor the compiler installed by Dockerfile.tree without inheriting arbitrary paths.
if [[ -d /opt/k7b-tree ]]; then
    export PYTHONPATH="/opt/k7b-tree:$PYTHONPATH"
    python -B - <<'TREE'
from importlib import metadata, util
from pathlib import Path
spec = util.find_spec("triton")
if (metadata.version("flagtree") != "0.7.0+metax" or not spec or not spec.origin
        or not Path(spec.origin).resolve().is_relative_to("/opt/k7b-tree/triton")):
    raise RuntimeError("Expected the archived Triton package in /opt/k7b-tree")
TREE
fi
export MACA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MCCL_IB_HCA="$ROCE_HCA" NCCL_IB_HCA="$ROCE_HCA"
export MCCL_IB_GID_INDEX="${GID_INDEX:-3}" NCCL_IB_GID_INDEX="${GID_INDEX:-3}"
export MCCL_IB_DISABLE=0 NCCL_IB_DISABLE=0 MCCL_NET=IB NCCL_NET=IB
export MCCL_DEBUG=WARN NCCL_DEBUG=WARN
profile=${PROFILE:-short}
port=${PORT:-8000}
master_port=${MASTER_PORT:-29500}
output=${RUN_DIR:-/output}
[[ $NODE_RANK =~ ^[0-3]$ && $profile =~ ^(short|mid|long)$ ]]
[[ $output = /* && $MCCL_IB_GID_INDEX =~ ^[0-9]+$ ]]
if [[ $NODE_RANK == 0 ]]; then [[ $NODE_IP == "$MASTER_ADDR" ]]; else [[ $NODE_IP != "$MASTER_ADDR" ]]; fi
dry=0
args=()
while (( $# )); do
    case $1 in
        --dry-run) dry=1; args+=("$1"); shift ;;
        --trace-dir)
            [[ $# -ge 2 && $2 = /* && $profile == short ]] || exit 2
            args+=("$1" "$2"); shift 2 ;;
        *) echo "Usage: launch.sh [--trace-dir /path] [--dry-run]" >&2; exit 2 ;;
    esac
done
if (( !dry )); then
    [[ -f /.dockerenv && -r /model/model.safetensors.index.json && ! -e "$output/workers" ]] || {
        echo "Use the installed container with /model and a fresh RUN_DIR." >&2; exit 1
    }
    # The public base has no iproute2. Check the interface and both ports directly.
    python -B - "$IFACE" "$NODE_IP" "$MASTER_ADDR" "$port" "$master_port" <<'PY'
import fcntl, socket, struct, sys
from ipaddress import IPv4Address

interface, local, master, port, rendezvous = sys.argv[1:]
IPv4Address(master)
socket.if_nametoindex(interface)
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
    addr = fcntl.ioctl(s, 0x8915, struct.pack("256s", interface.encode()))
    if socket.inet_ntoa(addr[20:24]) != local:
        raise SystemExit(f"Expected {local} on {interface}")
for p in (int(port), int(rendezvous)):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", p))
PY
    IFS=, read -ra hcas <<<"$ROCE_HCA"
    for dev in "${hcas[@]}"; do
        [[ $dev =~ ^[[:alnum:]_.-]+$ && -d /sys/class/infiniband/$dev ]]
    done
    mx-smi --show-process | grep -i 'no process found' >/dev/null
    mx-smi --show-unavailable-reason | awk '/^ +available *$/ {n++} END {exit n!=8}'
    mx-smi --show-memory | awk '/vram used / && !/vis_vram/ {n++; if ($(NF-1)>4194304) busy=1} END {exit n!=8 || busy}'
fi
exec python -B examples/deepseek_v4_pro_metax.py --mode k7b --model /model \
    --node-rank "$NODE_RANK" --node-ip "$NODE_IP" --master-addr "$MASTER_ADDR" \
    --host 127.0.0.1 --port "$port" --master-port "$master_port" --interface "$IFACE" \
    --profile "$profile" --registration-dir "$output/workers" "${args[@]}"
