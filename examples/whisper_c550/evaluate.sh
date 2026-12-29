#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run on the server host after starting Whisper. FlagEval provides its datasets.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
: "${OUTPUT:?Set OUTPUT to a new directory}"
image=harbor.baai.ac.cn/flageval/audio-offline-eval@sha256:17326930ca1df5a2c9a0cbccbd0df421ed568fd9e2981efc4effc8d724daca61
mkdir -m 700 -- "$OUTPUT"
docker run --rm --network host --workdir /workspace \
    -v "$here/evaluation:/evaluation:ro" -v "$(cd "$OUTPUT" && pwd -P):/results" \
    --entrypoint python "$image" /evaluation/run.py --port "${PORT:-18783}"
