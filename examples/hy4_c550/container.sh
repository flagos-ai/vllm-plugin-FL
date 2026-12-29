#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Start rank 1 first, then rank 0. Each terminal owns only its local container.
set -euo pipefail
if [[ ${1:-} == --help ]]; then
    echo "MODEL_PATH=<Hy4-preview-W8A8-linear-moe> NODE_RANK=0|1 NODE_IP=<local> MASTER_ADDR=<PP0> SOCKET_IFNAME=<nic> ROCE_HCA=<list> bash $0 [--dry-run]"
    echo "Optional: IMAGE=hy4-final PORT=8058 MASTER_PORT=29658 TRACE_DIR=<new absolute directory>"
    exit 0
fi
: "${MODEL_PATH:?Set the absolute checkpoint path}" "${MASTER_ADDR:?Set PP0 IPv4}" "${NODE_IP:?Set local IPv4}"
: "${SOCKET_IFNAME:?Set the RDMA interface}" "${ROCE_HCA:?Comma-separated RoCE devices}"
[[ ${NODE_RANK:-} =~ ^[01]$ && $MODEL_PATH = /* && $MODEL_PATH != *:* ]] || exit 2
if [[ $NODE_RANK == 0 ]]; then [[ $MASTER_ADDR == "$NODE_IP" ]]; else [[ $MASTER_ADDR != "$NODE_IP" ]]; fi
args=(--rm --init --network host --shm-size 32g --ulimit memlock=-1:-1
    --device /dev/mxcd --device /dev/dri --device /dev/infiniband
    -v "$MODEL_PATH:/model:ro" -e "NODE_RANK=$NODE_RANK" -e "NODE_IP=$NODE_IP"
    -e "MASTER_ADDR=$MASTER_ADDR" -e "PORT=${PORT:-8058}" -e "MASTER_PORT=${MASTER_PORT:-29658}"
    -e "SOCKET_IFNAME=$SOCKET_IFNAME" -e "NCCL_IB_HCA=$ROCE_HCA" -e "MCCL_IB_HCA=$ROCE_HCA"
    -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1)
if [[ -n ${TRACE_DIR:-} ]]; then
    [[ $TRACE_DIR = /* && $TRACE_DIR != *:* ]] || exit 2
    args+=(-v "$TRACE_DIR:/trace" -e HY4_TRACE_DIR=/trace)
fi
if [[ $# == 1 && $1 == --dry-run ]]; then
    printf '%q ' docker run "${args[@]}" "${IMAGE:-hy4-final}"; echo; exit 0
fi
[[ $# == 0 ]] || exit 2
test -s "$MODEL_PATH/model.safetensors.index.json"
ip -o -4 addr show dev "$SOCKET_IFNAME" | grep -Fq " $NODE_IP/"
IFS=, read -ra hca <<<"$ROCE_HCA"
for dev in "${hca[@]}"; do test -d "/sys/class/infiniband/$dev"; done
if [[ -n ${TRACE_DIR:-} ]]; then mkdir -m 700 -- "$TRACE_DIR"; fi
exec docker run "${args[@]}" "${IMAGE:-hy4-final}"
