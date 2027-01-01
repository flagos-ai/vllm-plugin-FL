#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Start rank 1 first, then rank 0. Each terminal owns only its local container.
set -euo pipefail
if [[ ${1:-} == --help ]]; then
    echo "MODEL_PATH=<Hy4-preview-W8A8-linear-moe> NODE_RANK=0|1 NODE_IP=<local> MASTER_ADDR=<PP0> SOCKET_IFNAME=<nic> ROCE_HCA=<list> bash $0 [--dry-run|--check]"
    echo "Optional: IMAGE=hy4-final PORT=8058 MASTER_PORT=29658 TRACE_DIR=<new absolute directory>"
    echo "Use --check on both hosts for startup only. It stops each local container after /health."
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
    -e "RES_OPTIONS=attempts:1 timeout:1" -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1)
if [[ -n ${TRACE_DIR:-} ]]; then
    [[ $TRACE_DIR = /* && $TRACE_DIR != *:* ]] || exit 2
    args+=(-v "$TRACE_DIR:/trace" -e HY4_TRACE_DIR=/trace -e "HY4_TRACE_GRAPHS=${HY4_TRACE_GRAPHS:-current}")
elif [[ -n ${HY4_TRACE_GRAPHS:-} ]]; then
    echo 'HY4_TRACE_GRAPHS requires TRACE_DIR' >&2
    exit 2
fi
if [[ $# == 1 && $1 == --dry-run ]]; then
    printf '%q ' docker run "${args[@]}" "${IMAGE:-hy4-final}"; echo; exit 0
fi
[[ $# == 0 || ( $# == 1 && $1 == --check ) ]] || exit 2
[[ $ROCE_HCA =~ ^[[:alnum:]_.-]+(,[[:alnum:]_.-]+)*$ ]] || exit 2
for port in "${PORT:-8058}" "${MASTER_PORT:-29658}"; do
    [[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]] || exit 2
    listeners=$(ss -H -lnt "sport = :$port")
    [[ -z $listeners ]] || { echo "Port $port is already in use" >&2; exit 1; }
done
# Refuse any partly occupied host. Use the VRAM column, not the power column.
mx-smi | awk -F'|' '
    /MetaX C550/ { card=1; next }
    card && /MiB/ {
        split($4,m,"/")
        if (m[1] ~ /^[[:space:]]*[0-9]+[[:space:]]*$/ && m[1]+0 < 1200 && $5 ~ /^ *Available/) n++
        card=0
    }
    END { exit n != 8 }' || { echo 'Eight idle C550 cards required' >&2; exit 1; }
test -s "$MODEL_PATH/model.safetensors.index.json"
ip -o -4 addr show dev "$SOCKET_IFNAME" | grep -Fq " $NODE_IP/"
IFS=, read -ra hca <<<"$ROCE_HCA"
for dev in "${hca[@]}"; do test -d "/sys/class/infiniband/$dev"; done
if [[ -n ${TRACE_DIR:-} ]]; then mkdir -m 700 -- "$TRACE_DIR"; fi
if [[ ${1:-} == --check ]]; then
    command -v curl >/dev/null
    limit=${STARTUP_TIMEOUT:-1800}
    [[ $limit =~ ^[1-9][0-9]{0,4}$ ]] || exit 2
    cid=$(docker run -d "${args[@]}" -e VLLM_LOGGING_LEVEL=INFO "${IMAGE:-hy4-final}")
    # Called by the EXIT trap below.
    # shellcheck disable=SC2317,SC2329
    cleanup() {
        local rc=$?
        trap - EXIT INT TERM
        if (( rc )); then docker logs --tail 80 "$cid" >&2 || true; fi
        docker stop -t 30 "$cid" >/dev/null 2>&1 || ! docker inspect "$cid" >/dev/null 2>&1
        exit "$rc"
    }
    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    echo "HY4 check PP$NODE_RANK container $cid"
    docker logs --follow "$cid" &
    deadline=$((SECONDS+limit))
    while ((SECONDS < deadline)); do
        [[ $(docker inspect -f '{{.State.Running}}' "$cid") == true ]] || exit 1
        if curl -fsS --max-time 3 --noproxy '*' "http://$MASTER_ADDR:${PORT:-8058}/health" >/dev/null 2>&1; then
            echo "PP$NODE_RANK HY4 ready (HTTP health)"
            # Both hosts observe the same API before the head tears it down.
            sleep $((10+10*NODE_RANK))
            exit 0
        fi
        sleep 2
    done
    echo "HY4 startup timed out" >&2
    exit 1
fi
exec docker run "${args[@]}" "${IMAGE:-hy4-final}"
