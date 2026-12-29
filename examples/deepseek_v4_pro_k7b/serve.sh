#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
# From this PR's root, build the image as shown in the adjacent Dockerfile.
# Set MODEL_DIR, NODE_RANK, NODE_IP, MASTER_ADDR, IFACE and ROCE_HCA on each
# node, then start the same profile on all four hosts (one local TP8 per host):
# PROFILE=short bash examples/deepseek_v4_pro_k7b/serve.sh
# On the first stage, check /health and /v1/models on 127.0.0.1:${PORT:-8000}.
# For an independent profiling deployment pass --trace-dir /output/profile.
# Set RUN_DIR to a new directory when repeating an earlier profile.
set -euo pipefail
: "${MODEL_DIR:?Absolute DeepSeek-V4-Pro-0813-W8A8 directory}"
: "${NODE_RANK:?Select one pipeline stage (0..3)}"
: "${NODE_IP:?IPv4 of this stage}"
: "${MASTER_ADDR:?IPv4 of stage 0}"
: "${IFACE:?Local communication interface}"
: "${ROCE_HCA:?Local comma-separated RoCE devices}"
profile=${PROFILE:-short}
port=${PORT:-8000}
master_port=${MASTER_PORT:-29500}
image=${K7B_IMAGE:-fl-deepseek-v4-pro:k7b}
[[ $NODE_RANK =~ ^[0-3]$ && $profile =~ ^(short|mid|long)$ ]]
[[ $MODEL_DIR = /* && -r $MODEL_DIR/model.safetensors.index.json ]]
[[ $NODE_RANK != 0 || $MASTER_ADDR == "$NODE_IP" ]]
[[ $port =~ ^[0-9]+$ && $master_port =~ ^[0-9]+$ ]]
if ss -H -lnt | grep -E ":($port|$master_port) " >/dev/null; then
    echo 'The HTTP or rendezvous port is already in use' >&2
    exit 1
fi
ip -o -4 addr show dev "$IFACE" | grep -F " $NODE_IP/" >/dev/null
IFS=, read -ra hcas <<<"$ROCE_HCA"
for dev in "${hcas[@]}"; do
    [[ $dev =~ ^[[:alnum:]_.-]+$ && -d /sys/class/infiniband/$dev ]]
done
# Refuse to overlap an existing workload on any of this host's eight cards.
mx-smi --show-process | grep -i 'no process found' >/dev/null
mx-smi --show-unavailable-reason | awk '/^ +available *$/ {n++} END {exit n!=8}'
mx-smi --show-memory | awk '/vram used / && !/vis_vram/ {n++; if ($(NF-1)>4194304) busy=1} END {exit n!=8 || busy}'
output=${RUN_DIR:-"$PWD/run-$profile-pp$NODE_RANK"}
mkdir -m 700 -- "$output"
output=$(cd "$output" && pwd -P)
driver=()
if [[ -n ${ROCE_DRIVER:-} ]]; then
    verbs=$(readlink -f /usr/lib/x86_64-linux-gnu/libibverbs.so.1)
    [[ -f $ROCE_DRIVER && -f $verbs ]]
    driver+=(--mount "type=bind,src=$verbs,dst=/usr/lib/x86_64-linux-gnu/libibverbs.so.1,readonly")
    driver+=(--mount "type=bind,src=$(readlink -f "$ROCE_DRIVER"),dst=/usr/lib/x86_64-linux-gnu/libibverbs/${ROCE_DRIVER##*/},readonly")
fi
exec docker run --rm --pull never --name "k7b-$profile-pp$NODE_RANK" \
    --network host --ipc host --ulimit memlock=-1:-1 \
    --device /dev/dri --device /dev/mxcd --device /dev/infiniband \
    --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly" \
    --mount "type=bind,src=$output,dst=/output" "${driver[@]}" \
    -e MACA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    -e MCCL_IB_HCA="$ROCE_HCA" -e NCCL_IB_HCA="$ROCE_HCA" \
    -e MCCL_IB_GID_INDEX="${GID_INDEX:-3}" -e NCCL_IB_GID_INDEX="${GID_INDEX:-3}" \
    -e MCCL_IB_DISABLE=0 -e NCCL_IB_DISABLE=0 -e MCCL_NET=IB -e NCCL_NET=IB \
    -e MCCL_DEBUG=WARN -e NCCL_DEBUG=WARN "$image" \
    --node-rank "$NODE_RANK" --node-ip "$NODE_IP" --master-addr "$MASTER_ADDR" \
    --host 127.0.0.1 --port "$port" --master-port "$master_port" --interface "$IFACE" \
    --profile "$profile" --registration-dir /output/workers "$@"
