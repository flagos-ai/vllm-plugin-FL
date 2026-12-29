#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# MODEL_PATH is a complete openai/whisper-large-v3 snapshot.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
if [[ ${1:-} == --help ]]; then
    echo "MODEL_PATH=<checkpoint> GPU=<device> [PORT=18783] bash $0 [--dry-run]"
    exit 0
fi
: "${MODEL_PATH:?Point MODEL_PATH at openai/whisper-large-v3}" "${GPU:?Select a C550}"
(cd "$MODEL_PATH" && sha256sum -c --quiet "$here/checkpoint.sha256")
export PYTHONPATH="$here/../..${PYTHONPATH:+:$PYTHONPATH}"
exec python "$here/serve.py" --model-dir "$MODEL_PATH" --gpu "$GPU" --host 127.0.0.1 --port "${PORT:-18783}" "$@"
