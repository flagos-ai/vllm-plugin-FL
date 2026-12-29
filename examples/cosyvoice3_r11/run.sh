#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$here/../.." && pwd -P)
judge=harbor.baai.ac.cn/flageval/audio-offline-eval@sha256:17326930ca1df5a2c9a0cbccbd0df421ed568fd9e2981efc4effc8d724daca61
image=${CV3_IMAGE:-cv3-c550:r11}
usage() {
    cat <<'EOF'
Run on a Docker host with C550 drivers, Python >=3.10 and access to public registries.
All input and destination paths are absolute. Keep OUTPUT on a writable disk.
  bash examples/cosyvoice3_r11/run.sh build
  bash examples/cosyvoice3_r11/run.sh check-evaluator  # optional CPU check, no data needed
  MODEL_DIR=/checkpoint bash examples/cosyvoice3_r11/run.sh fetch-model  # optional, new directory, curl, 5.43 GB
  MODEL_DIR=/checkpoint bash examples/cosyvoice3_r11/run.sh export  # if vllm/ missing
  MODEL_DIR=/checkpoint bash examples/cosyvoice3_r11/run.sh verify
  MODEL_DIR=/checkpoint GPU=0 bash examples/cosyvoice3_r11/run.sh load
Only load initializes the model and exits immediately. Separate evaluation commands:
  export MODEL_DIR=/checkpoint GPU=0 SEED_EN=/dataset/seedtts_testset/en
  export TTS_INPUT=/eval/tts-input WHISPER_PT=/weights/large-v3.pt PARA_DIR=/weights/paraformer-zh
  bash examples/cosyvoice3_r11/run.sh retest /new/throughput
  bash examples/cosyvoice3_r11/run.sh capture /new/trace
  # Edit trace/run/profile/review.csv using the trace and loads.jsonl, then check it.
  bash examples/cosyvoice3_r11/run.sh review /new/trace
  bash examples/cosyvoice3_r11/run.sh quality /new/quality
  bash examples/cosyvoice3_r11/run.sh score /new/quality
  bash examples/cosyvoice3_r11/run.sh audit /new/quality
quality generates four sets of ten WAVs. score uses CPU only. audit rereads results.
EOF
}
mode=${1:-help}
case "$mode" in
    help|-h|--help) usage; exit 0 ;;
    build)
        # Fetch public sources and distributions, then build without networking.
        base=$(awk '$1=="FROM" {print $2}' "$here/Dockerfile" | tail -1)
        engine=$(awk '$1=="FROM" {print $2}' "$here/Dockerfile" | head -1)
        docker pull "$engine"
        docker pull "$base"
        stage=$(mktemp -d "${TMPDIR:-/tmp}/cv3-build.XXXXXXXX")
        echo "Build directory: $stage"
        files=(
            pyproject.toml setup.py LICENSE README.md .dockerignore vllm_fl
            requirements/cosyvoice3-metax.txt requirements/cosyvoice3-public.txt
            examples/cosyvoice3_c550.py examples/cosyvoice3_c550_prepare.py
            examples/cosyvoice3_c550.sh examples/cosyvoice3_r11
        )
        if [[ -e "$repo/.git" ]]; then
            git -C "$repo" archive HEAD "${files[@]}" | tar -x -C "$stage"
        else
            # Also accept an extracted GitHub source archive on hosts without Git.
            tar -C "$repo" --exclude=__pycache__ --exclude='*.pyc' \
                -cf - "${files[@]}" | tar -x -C "$stage"
        fi
        cat "$stage"/requirements/cosyvoice3-*.txt > "$stage/overlay.txt"
        docker run --rm --pull never --entrypoint /opt/conda/bin/python \
            -v "$stage:/stage" "$base" -B /stage/examples/cosyvoice3_r11/fetch.py \
            /stage/public --lock /stage/overlay.txt
        docker build --network none -t "$image" -f "$stage/examples/cosyvoice3_r11/Dockerfile" "$stage"
        exit 0 ;;
    fetch-model)
        [[ $# == 1 ]] || { usage; exit 2; }
        : "${MODEL_DIR:?Provide a new absolute path for the 2512 checkpoint}"
        [[ $MODEL_DIR == /* && $MODEL_DIR != *:* ]]
        exec python3 -B "$repo/examples/cosyvoice3_c550_prepare.py" --fetch-model --model-dir "$MODEL_DIR" ;;
    check-evaluator)
        [[ $# == 1 ]] || { usage; exit 2; }
        docker pull "$judge"
        exec docker run --rm --pull never --network none --cpus=1 --read-only \
            -v "$here/score.py:/cv3-score.py:ro" --entrypoint python "$judge" \
            -B /cv3-score.py check ;;
    export|verify|load) [[ $# == 1 ]] || { usage; exit 2; } ;;
    quality|score|audit|retest|capture|review)
        [[ $# == 2 && "$2" == /* && "$2" != *:* ]] || { usage; exit 2; }
        output="$2" ;;

    *) usage; exit 2 ;;
esac
if [[ $mode == review || $mode == score || $mode == audit ]]; then output="$output/run"; fi
if [[ $mode == review ]]; then
    exec python3 -B "$here/capture.py" "$output/profile/review.csv"
fi
case "$mode" in
    quality|score|audit)
        : "${TTS_INPUT:?Provide the tts-input directory with datasets/ and tts/}"
        [[ $TTS_INPUT == /* && $TTS_INPUT != *:* && -d $TTS_INPUT ]]
        if [[ $mode == audit ]]; then
            exec python3 -B "$here/quality.py" "$TTS_INPUT" --results "$output"
        fi ;;
esac
: "${MODEL_DIR:?Set MODEL_DIR to the complete CosyVoice3-0.5B-2512 checkpoint}"
[[ $MODEL_DIR == /* && $MODEL_DIR != *:* && -d $MODEL_DIR ]]
common=(--rm --init --network none --shm-size=8g)
if [[ $mode == score ]]; then
    : "${WHISPER_PT:?Provide Whisper large-v3.pt}" "${PARA_DIR:?Provide the Paraformer-zh directory}"
    [[ $WHISPER_PT == /* && $WHISPER_PT != *:* && $PARA_DIR == /* && $PARA_DIR != *:* ]]
    python3 -B "$here/quality.py" "$TTS_INPUT" --judges "$WHISPER_PT" "$PARA_DIR"
    docker image inspect "$judge" >/dev/null 2>&1 || docker pull "$judge"
    for name in seed-tts-cn seed-tts-en cv3-tts-cn cv3-tts-en; do
        test -s "$output/$name/predictions.jsonl"
        test ! -e "$output/$name/result.json"
    done
    for name in seed-tts-cn seed-tts-en cv3-tts-cn cv3-tts-en; do
        manifest=${name/cv3-tts/cv3-eval}.jsonl
        docker run "${common[@]}" --pull never --cpus=8 \
            -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=1 \
            -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 \
            -v "$TTS_INPUT/tts:/data/datasets/tts:ro" \
            -v "$TTS_INPUT/datasets/$manifest:/workspace/datasets/$manifest:ro" \
            -v "$MODEL_DIR:/data/models/Fun-CosyVoice3-0.5B-2512:ro" \
            -v "$PARA_DIR:/data/judges/paraformer-zh:ro" \
            -v "$WHISPER_PT:/root/.cache/whisper/large-v3.pt:ro" \
            -v "$output/$name:/workspace/results/$name" \
            -v "$here/score.py:/cv3-score.py:ro" --entrypoint python "$judge" -B /cv3-score.py "$name"
    done
    python3 -B "$here/quality.py" "$TTS_INPUT" --results "$output" | tee "$output/scores.jsonl"
    exit 0
fi
if [[ $mode == export ]]; then
    exec docker run "${common[@]}" --pull never -v "$MODEL_DIR:/model" "$image" export
fi
common+=(--pull never -v "$MODEL_DIR:/model:ro")
if [[ $mode == verify ]]; then
    exec docker run "${common[@]}" "$image" verify
fi
: "${GPU:?Select a C550 reserved for this process}"
[[ $GPU =~ ^[0-7]$ ]]
smi=$(mx-smi)
slot=$(awk -F'|' -v gpu="$GPU" '
  /MetaX C550/ {selected=(int($3)==gpu); addr=$4; gsub(/ /,"",addr); next}
  selected && /MiB/ {split($4,m,"/"); if(m[1]+0<1200 && $5 ~ /^ *Available/) print tolower(addr); selected=0}
' <<< "$smi")
[[ $slot =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]] || { echo "C550 unavailable" >&2; exit 1; }
devices=(--device /dev/mxcd)
for file in "/sys/bus/pci/devices/$slot/drm/"{card[0-9]*,renderD[0-9]*}; do
    name=${file##*/}
    if [[ $name =~ ^(card|renderD)[0-9]+$ && -c /dev/dri/$name ]]; then
        devices+=(--device "/dev/dri/$name")
    fi
done
[[ ${#devices[@]} -eq 6 ]] || { echo "Check C550 DRM mapping" >&2; exit 1; }
common+=("${devices[@]}" -e GPU=0 --ulimit memlock=-1 --ulimit stack=67108864)
if [[ $mode == load ]]; then
    exec docker run "${common[@]}" "$image" load
fi
if [[ $mode == quality ]]; then
    python3 -B "$here/quality.py" "$TTS_INPUT"
    common+=(-v "$TTS_INPUT:/inputs:ro")
    manifest=/inputs
else
    : "${SEED_EN:?Provide en/ with meta.lst and prompt-wavs/}"
    [[ $SEED_EN == /* && $SEED_EN != *:* && -f $SEED_EN/meta.lst ]]
    common+=(-v "$SEED_EN:/inputs:ro")
    manifest=/inputs/meta.lst
fi
[[ ! -e $output && ! -L $output ]]
mkdir -- "$output"
# Bind only a fresh directory; the entry point creates its result subdirectory.
exec docker run "${common[@]}" -v "$output:/out" "$image" "$mode" "$manifest" /out/run
