#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# MODEL_DIR=... GPU=0 PORT=8000 bash container.sh [archive|coverage|retrieval|check]
# Optional WHEELHOUSE is a directory with the hash-pinned transformers wheel.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/../.." && pwd -P)
base=harbor.baai.ac.cn/flagrelease-public/metax-plugin-0.32.0@sha256:1e73934aa791993ed5a67e1fc30eae952813ce4c27ef67b6d38abac574b53e1b
mode=${1:-archive}
if [[ $mode == --help ]]; then
    cat <<'HELP'
python3 prepare.py model /model/path
python3 prepare.py retrieval /mteb/path  # retrieval only
MODEL_DIR=/model/path GPU=0 PORT=8000 bash container.sh [check|archive|coverage|retrieval|native]
The release image pins PyTorch 2.10.0+metax3.9.0.8 for E1.
Use a BF16 checkpoint and one idle C550. Set WHEELHOUSE for offline wheel install.
Set OUTPUT_DIR to a writable directory for logs and results.
native: rebuild an independent MetaX reference for the same three profile windows:
    docker build --pull -t qwen-e1-native -f Dockerfile.native .
    MODEL_DIR=/model/path GPU=0 bash container.sh native
    docker exec CONTAINER bash /example/evaluate.sh profile
Stop before switching modes. Repeat profile with container.sh coverage.
Verify the pair on the host, fill the FL review.csv manually, then run review:
    python3 evaluate.py slots --run /archive/run --native /native/run
    python3 evaluate.py review --run /archive/run --native /native/run
check: validate /health and stop immediately. No inference requests.
archive: keep the E1 server up. Use the printed container ID in another terminal:
    docker exec CONTAINER bash /example/evaluate.sh profile
    docker exec CONTAINER bash /example/evaluate.sh bench
Review the three trace windows and fill results/profile/review.csv before review.
For throughput alone, omit profile and review. Optionally prepare once before bench:
    docker exec CONTAINER bash /example/evaluate.sh prepare
This sends 8 + 16 requests per length without profiling. For 1K and 4K only, use:
    docker exec CONTAINER bash /example/evaluate.sh prepare --lengths 1024 4096
    docker exec CONTAINER bash /example/evaluate.sh bench --lengths 1024 4096
Both actions default to all three lengths. Select lengths separately for each action.
Report results/startup-preparation/summary.json alongside the measured throughput.
retrieval: set MTEB_DIR with scifact/ and arguana/ on the host before starting:
    docker exec CONTAINER bash /example/evaluate.sh retrieval
Only run one action at a time. Use Ctrl+C in the server terminal to stop.
HELP
    exit 0
fi
case "$mode" in
    archive|check|coverage) preset=archive ;;
    native) preset=native; base=${E1_NATIVE_IMAGE:-qwen-e1-native} ;;
    retrieval) preset=retrieval ;;
    *) echo 'Use archive, coverage, retrieval, native or check' >&2; exit 2 ;;
esac
gpu=${GPU:-0}
port=${PORT:-8000}
[[ $gpu =~ ^[0-7]$ && $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]]
model=$(realpath "${MODEL_DIR:?Set MODEL_DIR to the BF16 checkpoint directory}")
test -d "$model"
(cd "$model" && sha256sum --quiet -c "$root/examples/qwen3_vl_embedding_metax/checkpoint.sha256")
parent=${OUTPUT_DIR:-$HOME/qwen3-vl-e1}
mkdir -p "$parent"
work=$(mktemp -d "$(realpath "$parent")/$preset.XXXXXXXX")
mkdir -p "$work"/{tmp,cache,results,traces}
echo "Run directory: $work"
if [[ $mode != native ]] && ! docker image inspect "$base" >/dev/null 2>&1; then docker pull "$base"; fi
docker image inspect --format '{{.Id}}' "$base" > "$work/image.txt"
(cd "$root" && find vllm_fl examples/qwen3_vl_embedding_metax -type f \
    \( -name '*.py' -o -name '*.sh' -o -name '*.txt' -o -name '*.json' \) \
    -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > "$work/source.sha256"
args=()
if [[ $mode == coverage ]]; then
    args+=(-e VLLM_FL_QWEN3_SLOT_DIR=/work/slot-mapping)
fi
if [[ -n ${WHEELHOUSE:-} ]]; then
    test -d "$WHEELHOUSE"
    args+=(--mount "type=bind,src=$(realpath "$WHEELHOUSE"),dst=/wheels,readonly")
fi
if [[ $preset == retrieval ]]; then
    : "${MTEB_DIR:?Set MTEB_DIR to a directory with scifact and arguana}"
    test -d "$MTEB_DIR/scifact"
    test -d "$MTEB_DIR/arguana"
    args+=(--mount "type=bind,src=$(realpath "$MTEB_DIR"),dst=/mteb,readonly")
fi
if [[ $mode != native ]]; then
    args+=(--mount "type=bind,src=$root/vllm_fl,dst=/plugin/vllm_fl,readonly"
           -e GEMS_VENDOR=metax -e VLLM_PLUGINS=fl -e USE_FLAGGEMS=1 -e USE_FLAGTUNE=0)
fi
# Reject active cards. Expose just this PCI device to the container as GPU 0.
mx-smi > "$work/cards.txt"
pci=$(awk -F'|' -v g="$gpu" '
  /MetaX C550/ {
    selected=(int($3)==g)
    if (selected) {pci=$4; gsub(/ /, "", pci); idle=($5 ~ /^ *0%/)}
    next
  }
  selected && /MiB/ {
    split($4,m,"/")
    if (idle && m[1]+0<1200 && $5 ~ /^ *Available/) print pci
    selected=0
  }' "$work/cards.txt")
if [[ ! $pci =~ ^[[:xdigit:]]{4}:[[:xdigit:]]{2}:[[:xdigit:]]{2}\.[0-7]$ ]] ||
    grep -Eq "^\\| +$gpu +[0-9]+ +[^ ]+ +[0-9]+ *\\|" "$work/cards.txt"; then
    echo "Cannot establish C550 $gpu is idle" >&2; exit 1
fi
devices=()
for n in "/sys/bus/pci/devices/$pci/drm/"{card[0-9]*,renderD[0-9]*}; do
    if [[ ${n##*/} =~ ^(card|renderD)[0-9]+$ && -c /dev/dri/${n##*/} ]]; then
        devices+=(--device "/dev/dri/${n##*/}")
    fi
done
[[ ${#devices[@]} == 4 ]] || { echo "C550 DRM nodes missing" >&2; exit 1; }
listeners=$(ss -H -lnt "sport = :$port")
[[ -z $listeners ]] || { echo "Port $port is occupied" >&2; exit 1; }
id=$(docker run --pull=never --detach --init --network host --shm-size 16g \
    --device /dev/mxcd "${devices[@]}" "${args[@]}" --workdir /work \
    --mount "type=bind,src=$model,dst=/model,readonly" \
    --mount "type=bind,src=$root/examples/qwen3_vl_embedding_metax,dst=/example,readonly" \
    --mount "type=bind,src=$work,dst=/work" \
    --mount "type=bind,src=$work/tmp,dst=/tmp" \
    --mount "type=bind,src=$work/cache,dst=/root/.cache" \
    -e MACA_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES=0 -e GPU=0 \
    -e PORT="$port" -e MODEL_DIR=/model -e E1_PRESET="$preset" \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
    -e VLLM_NO_USAGE_STATS=1 \
    -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800 -e VLLM_USE_V2_MODEL_RUNNER=0 \
    -e HF_HUB_OFFLINE=1 \
    --entrypoint /bin/bash "$base" /example/entrypoint.sh)
[[ $id =~ ^[0-9a-f]{64}$ ]]
printf '%s\n' "$id" >"$work/cid"
# Invoked by the EXIT trap below.
# shellcheck disable=SC2317,SC2329
cleanup() {
    if (( $? )); then docker logs --tail 60 "$id" >&2 || true; fi
    docker stop -t 30 "$id" >/dev/null && docker rm "$id" >/dev/null
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "Container: $id"
for ((i=0; i<360; i++)); do
    [[ $(docker inspect --format '{{.State.Running}}' "$id") == true ]]
    if curl --noproxy '*' -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
        if [[ $mode == check ]]; then
            echo "HTTP 200 /health on port $port"
            exit 0
        fi
        curl --noproxy '*' -fsS --max-time 10 "http://127.0.0.1:$port/v1/models" >"$work/models.json"
        grep -q 'Qwen3-VL-Embedding-8B' "$work/models.json"
        echo "Ready at http://127.0.0.1:$port"
        echo "Run in another terminal: docker exec $id bash /example/evaluate.sh --help"
        echo 'Press Ctrl+C to stop.'
        while [[ $(docker inspect --format '{{.State.Running}}' "$id") == true ]]; do sleep 3; done
        exit 1
    fi
    sleep 5
done
echo 'Timed out waiting for E1' >&2
exit 1
