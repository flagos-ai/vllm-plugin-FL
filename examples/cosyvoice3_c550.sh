#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
# Run inside an existing MetaX environment. Only setup needs network access.
set -euo pipefail
usage() {
    cat <<'EOF'
Set CV3_ENV to a new work directory and MODEL_DIR to the trusted 2512 checkpoint.
Use the Python 3.12.11 MetaX stack pinned in cosyvoice3_c550_prepare.py.
Expose only the allocated C550 to the container. GPU is its container index.
  bash examples/cosyvoice3_c550.sh setup        # install pinned sources and dependencies
  bash examples/cosyvoice3_c550.sh prepare      # select a verified checkpoint in the public container
  bash examples/cosyvoice3_c550.sh export       # only when MODEL_DIR/vllm is missing
  bash examples/cosyvoice3_c550.sh verify       # CPU checks of versions and model files
  GPU=0 bash examples/cosyvoice3_c550.sh load   # initialize, then exit
  GPU=0 bash examples/cosyvoice3_c550.sh retest /path/to/en/meta.lst /new/output
  GPU=0 bash examples/cosyvoice3_c550.sh capture /path/to/en/meta.lst /new/trace
  GPU=0 bash examples/cosyvoice3_c550.sh quality /path/to/tts-input /new/results
Use examples/cosyvoice3_r11/run.sh on the Docker host to score all four groups.
Retest runs two complete passes. Only use load for a startup check.
EOF
}
mode=${1:-help}
case "$mode" in
    help|-h|--help) usage; exit 0 ;;
    setup|prepare|export|verify|load) [[ $# -eq 1 ]] || { usage; exit 2; } ;;
    retest|capture|quality) [[ $# -eq 3 ]] || { usage; exit 2; } ;;
    *) usage; exit 2 ;;
esac
repo=$(cd "$(dirname "$0")/.." && pwd -P)
: "${CV3_ENV:?Absolute path for the isolated R11 work directory}"
[[ $CV3_ENV == /* ]] || { usage; exit 2; }
source_dir="$CV3_ENV/CosyVoice"
py="$CV3_ENV/venv/bin/python"
if [[ $mode == setup ]]; then
    mkdir -- "$CV3_ENV"
    git clone --no-checkout https://github.com/FunAudioLLM/CosyVoice.git "$source_dir"
    git -C "$source_dir" checkout --detach 074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc
    git -C "$source_dir" submodule update --init --recursive -- third_party/Matcha-TTS
    python3 -m venv --system-site-packages "$CV3_ENV/venv"
    "$py" -m pip install --no-deps -r "$repo/requirements/cosyvoice3-metax.txt"
    "$py" -m pip install --no-build-isolation --no-deps -e "$repo"
    exit 0
fi
: "${MODEL_DIR:?Set MODEL_DIR to the checkpoint directory}"
export COSYVOICE_ROOT="$source_dir"
export PYTHONPATH="$repo:$source_dir:$source_dir/third_party/Matcha-TTS${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
check=(--model-dir "$MODEL_DIR")
if [[ $mode == export || $mode == prepare ]]; then check+=("--$mode"); fi
"$py" "$repo/examples/cosyvoice3_c550_prepare.py" "${check[@]}"
if [[ $mode == prepare || $mode == export || $mode == verify ]]; then exit 0; fi
[[ ${GPU:-} =~ ^[0-9]+$ ]] || { usage; exit 2; }
export MACA_VISIBLE_DEVICES="$GPU" CUDA_VISIBLE_DEVICES="$GPU"
run=(--model-dir "$MODEL_DIR" --profile r11)
if [[ $mode == load ]]; then
    run+=(--load-only)
elif [[ $mode == quality ]]; then
    for task in seed-tts cv3-tts; do
        "$py" "$repo/examples/cosyvoice3_c550.py" "${run[@]}" --quality-task "$task" --quality-input "$2" --output-dir "$3"
    done
    exit 0
else
    run+=(--manifest "$2" --output-dir "$3" --concurrency 16 --seedtts-en)
    if [[ $mode == capture ]]; then run+=(--capture); fi
fi
exec "$py" "$repo/examples/cosyvoice3_c550.py" "${run[@]}"
