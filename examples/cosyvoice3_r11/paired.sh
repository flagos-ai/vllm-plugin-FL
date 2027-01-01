#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
# Use only the CPU dependencies and model / data mounts from a prepared
# public install. The reference has its own vLLM, device runtime and cache.
set -euo pipefail
if [[ ${1:-} == --help ]]; then
    echo 'On the Docker host: bash paired.sh <running public container> <new directory under its /work mount>'
    echo 'Use an idle, reserved device. Set CV3_NATIVE_IMAGE for an authorized image mirror.'
    exit 0
fi
[[ $# == 2 ]]
cid=$(docker inspect --type container -f '{{.Id}}' "$1")
[[ $cid =~ ^[0-9a-f]{64}$ ]]
work=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/work"}}{{.Source}}{{end}}{{end}}' "$cid")
[[ $work == /* && -d $work && $work != *:* ]]
work=$(realpath "$work")
pair=$2
[[ $pair == /* && ${pair##*/} =~ ^[a-zA-Z0-9_-]+$ && ! -e $pair && ! -L $pair ]]
[[ $(realpath "$(dirname "$pair")") == "$work" ]]
pair="$work/${pair##*/}"
inside="/work/${pair##*/}"
seed="$work/datasets/seedtts_testset"
test -s "$seed/en/meta.lst"
selected=$(docker exec "$cid" cat /work/results/verified-model-dir)
if [[ $selected == /model ]]; then
    model=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/model"}}{{.Source}}{{end}}{{end}}' "$cid")
elif [[ $selected =~ ^/work/model-[a-z0-9_]{8}$ ]]; then
    model="$work/${selected##*/}"
else
    echo 'Prepare the verified checkpoint before capture' >&2
    exit 1
fi
[[ $model == /* && $model != *:* && -d $model ]]
mounts=$(docker inspect -f '{{range .HostConfig.Devices}}{{println .PathOnHost}}{{end}}' "$cid")
devices=()
while read -r d; do
    [[ $d =~ ^/dev/(mxcd|dri/(card|renderD)[0-9]+)$ && -c $d ]]
    devices+=(--device "$d")
done <<< "$mounts"
[[ ${#devices[@]} == 6 ]]
release=cr.metax-tech.com/public-ai-release/maca/vllm-metax@sha256:96bbee871d4ea038b123276eacd65f77825b093b9255157938e0b1628e121f0b
image=${CV3_NATIVE_IMAGE:-$release}
if ! docker image inspect "$image" >/dev/null 2>&1; then
    docker pull "$image"
fi
id=$(docker image inspect -f '{{.Id}}' "$image")
case "$id" in
    sha256:96bbee871d4ea038b123276eacd65f77825b093b9255157938e0b1628e121f0b|sha256:0bc5a58ee4c691503466787ba9f45410fbdd1f3e77fb2f1ce097edbd9da3c555) ;;
    *) echo 'Unexpected MetaX native image' >&2; exit 1 ;;
esac
umask 077
mkdir "$pair"
stage=$(mktemp -d "$pair/inputs.XXXXXXXX")
docker cp "$cid:/opt/cv3-pr" "$stage/pr"
docker cp "$cid:/opt/cv3-runtime/CosyVoice" "$stage/CosyVoice"
docker cp "$cid:/opt/cv3-inputs/downloads" "$stage/downloads"
printf '%s\n' "$id" > "$pair/native-image.txt"

docker run --rm --init --pull never --network none --shm-size 16g \
    --ulimit memlock=-1 --ulimit stack=67108864 "${devices[@]}" \
    -v "$stage:/inputs:ro" -v "$model:/model:ro" -v "$seed:/seed:ro" -v "$pair:/out" \
    -e CUDA_VISIBLE_DEVICES=0 -e MACA_VISIBLE_DEVICES=0 -w /inputs/pr \
    --entrypoint bash "$id" examples/cosyvoice3_r11/native.sh 2>&1 | tee "$pair/native.log"

docker exec -e MODEL_DIR="$selected" -e GPU=0 "$cid" \
    bash /opt/cv3-pr/examples/cosyvoice3_r11/container.sh capture \
    /work/datasets/seedtts_testset/en/meta.lst "$inside/r11" 2>&1 | tee "$pair/r11.log"
docker exec "$cid" /opt/cv3-runtime/venv/bin/python -B \
    /opt/cv3-pr/examples/cosyvoice3_r11/compare.py prepare "$inside"
docker cp "$cid:$inside/review.csv" "$pair/decisions.csv"
printf 'Edit %s/decisions.csv on the host. Keep the original evidence unchanged.\n' "$pair"
