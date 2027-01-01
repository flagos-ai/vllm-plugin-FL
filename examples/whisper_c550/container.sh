#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
mode=${1:-serve}
case "$mode" in
    --help)
        cat <<'HELP'
python3 examples/whisper_c550/prepare.py model /path/to/whisper-large-v3
python3 examples/whisper_c550/prepare.py test-clean /path/to/audio  # benchmark and traces only
docker build --pull -f examples/whisper_c550/Dockerfile -t whisper-wc81a .
MODEL_PATH=/path/to/whisper-large-v3 GPU=0 PORT=18783 bash examples/whisper_c550/container.sh [check|serve|profile|native]
Build the optional independent reference before native mode:
docker build --pull -t whisper-native -f examples/whisper_c550/Dockerfile.native examples/whisper_c550
For paired captures use native and profile sequentially with the same TEST_CLEAN.
Stop each after running its printed capture command, then use review.py --help.
check stops after HTTP 200 from /health. The other modes serve until Ctrl+C.
For evaluation set TEST_CLEAN to LibriSpeech/test-clean and OUTPUT_DIR to a writable
host directory. Use the printed container ID to run the requested client only.
HELP
        exit 0 ;;
    check|serve|profile|native) ;;
    *) echo 'Expected check, serve, profile or native' >&2; exit 2 ;;
esac
gpu=${GPU:?Select a C550}
port=${PORT:-18783}
image=${WHISPER_IMAGE:-whisper-wc81a}
if [[ $mode == native ]]; then image=${WHISPER_NATIVE_IMAGE:-whisper-native}; fi
[[ $gpu =~ ^[0-7]$ && $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]]
model=$(realpath "${MODEL_PATH:?Set MODEL_PATH to the Whisper checkpoint}")
(cd "$model" && sha256sum --quiet -c "$here/checkpoint.sha256")
parent=${OUTPUT_DIR:-$HOME/whisper-wc81a}
mkdir -p "$parent"
work=$(mktemp -d "$(realpath "$parent")/$mode.XXXXXXXX")
mkdir -p "$work"/{tmp,cache,results,traces}
echo "Run directory: $work"
docker image inspect --format '{{.Id}}' "$image" > "$work/image.txt"
args=()
if [[ -n ${TEST_CLEAN:-} ]]; then
    test -d "$TEST_CLEAN"
    args+=(--mount "type=bind,src=$(realpath "$TEST_CLEAN"),dst=/test-clean,readonly")
fi
profile=()
location=/opt/whisper-fl/examples/whisper_c550
if [[ $mode == profile || $mode == native ]]; then
    profile+=(--trace-dir /work/traces)
    args+=(-e WHISPER_TRACE_MODE="$mode")
fi
if [[ $mode == native ]]; then
    location=/opt/native
    args+=(--entrypoint /opt/conda/bin/python
           --mount "type=bind,src=$here/serve.py,dst=$location/serve.py,readonly"
           --mount "type=bind,src=$here/capture.py,dst=$location/capture.py,readonly")
    profile=("$location/serve.py" --profile native "${profile[@]}")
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
    if (idle && m[1]+0<1200 && $5 ~ /^ *Available/) print tolower(pci)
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
    --mount "type=bind,src=$work,dst=/work" \
    --mount "type=bind,src=$work/tmp,dst=/tmp" \
    --mount "type=bind,src=$work/cache,dst=/root/.cache" \
    -e MACA_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES=0 -e PORT="$port" \
    -e TRITON_CACHE_DIR=/work/triton -e TORCHINDUCTOR_CACHE_DIR=/work/inductor \
    -e VLLM_CACHE_ROOT=/work/vllm-cache -e GEMS_CACHE_PATH=/work/gems \
    -e FLAGGEMS_CACHE_DIR=/work/gems-code -e FLAGGEMS_DB_URL=sqlite:////work/gems.db \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
    "$image" "${profile[@]}" --model-dir /model --gpu 0 --host 127.0.0.1 --port "$port")
[[ $id =~ ^[0-9a-f]{64}$ ]]
printf '%s\n' "$id" >"$work/cid"
# Invoked indirectly by the EXIT trap.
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
        echo "Ready at http://127.0.0.1:$port"
        if [[ -n ${TEST_CLEAN:-} ]]; then
            if [[ $mode == profile || $mode == native ]]; then
                echo "docker exec $id python $location/capture.py --url http://127.0.0.1:$port --test-clean /test-clean --trace-dir /work/traces --output /work/results/capture"
            else
                echo "docker exec $id python $location/benchmark.py --url http://127.0.0.1:$port --model /model --test-clean /test-clean --output /work/results/bench"
            fi
        fi
        echo 'Press Ctrl+C to stop.'
        while [[ $(docker inspect --format '{{.State.Running}}' "$id") == true ]]; do sleep 3; done
        exit 1
    fi
    sleep 5
done
echo 'Timed out waiting for Whisper' >&2
exit 1
