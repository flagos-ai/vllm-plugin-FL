#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Serve whisper-large-v3 on one MTT S5000 and optionally transcribe one audio
# file. Run this inside a MUSA container with the official vLLM 0.28 stack and
# the FlagOS plugin installed (VLLM_PLUGINS=fl).
#
# Required:
#   MODEL_PATH   Local Whisper model directory (default: /models/whisper-large-v3)
# Optional:
#   AUDIO_PATH   Audio file to transcribe; omit to only start the server
#   PORT         Host loopback port (default: 8000)
#   VLLM_PLUGINS Plugin list (default: fl)
#   USE_FLAGGEMS Enable FlagGems ATen dispatch (default: 0 for this example)

set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/models/whisper-large-v3}"
PORT="${PORT:-8000}"
BASE_URL="http://127.0.0.1:${PORT}"
SERVER_LOG="$(mktemp -t whisper-large-v3-server.XXXXXX.log)"
export VLLM_PLUGINS="${VLLM_PLUGINS:-fl}"
export GEMS_VENDOR="${GEMS_VENDOR:-mthreads}"
# Whisper's performance path keeps FlagGems ATen dispatch and call-site routes
# off by default. USE_FLAGGEMS=0 does not disable the explicit FLASH_ATTN path's
# MUSA FA2 bindings, Triton KV-cache writer, or paged cross-attention
# specialization. For operator-coverage runs, set USE_FLAGGEMS=1 together with
# an explicit VLLM_FL_FLAGOS_WHITELIST.
export USE_FLAGGEMS="${USE_FLAGGEMS:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-16}"
export VLLM_OMP_NUM_THREADS_SET_BY_VLLM="${VLLM_OMP_NUM_THREADS_SET_BY_VLLM:-1}"

if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "Model directory does not contain config.json: ${MODEL_PATH}" >&2
  exit 1
fi
command -v vllm >/dev/null || {
  echo "vllm is not installed in this environment" >&2
  exit 1
}
command -v curl >/dev/null || {
  echo "curl is required for the health and transcription requests" >&2
  exit 1
}

vllm serve "${MODEL_PATH}" \
  --served-model-name whisper-large-v3 \
  --host 127.0.0.1 --port "${PORT}" \
  --dtype float16 --tensor-parallel-size 1 \
  --max-model-len 448 --max-num-seqs 512 \
  --max-num-batched-tokens 8192 \
  --generation-config vllm --seed 0 \
  --attention-backend FLASH_ATTN \
  --mm-encoder-attn-backend FLASH_ATTN \
  "$@" \
  >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!
trap 'kill "${SERVER_PID}" 2>/dev/null || true' EXIT

for _ in $(seq 1 180); do
  if curl -fsS --max-time 3 "${BASE_URL}/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "Server exited before becoming ready; see ${SERVER_LOG}" >&2
    exit 1
  fi
  sleep 2
done

if ! curl -fsS --max-time 3 "${BASE_URL}/health" >/dev/null 2>&1; then
  echo "Timed out waiting for ${BASE_URL}/health; see ${SERVER_LOG}" >&2
  exit 1
fi

if [[ -n "${AUDIO_PATH:-}" ]]; then
  if [[ ! -f "${AUDIO_PATH}" ]]; then
    echo "Audio file not found: ${AUDIO_PATH}" >&2
    exit 1
  fi
  curl --fail --show-error \
    -F "model=whisper-large-v3" \
    -F "file=@${AUDIO_PATH}" \
    -F "language=en" \
    -F "temperature=0" \
    -F "repetition_penalty=1" \
    -F "seed=0" \
    "${BASE_URL}/v1/audio/transcriptions"
else
  echo "Server ready at ${BASE_URL}; set AUDIO_PATH to send a transcription request."
  wait "${SERVER_PID}"
fi
