#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    echo 'MODEL_DIR=/path/to/Qwen3-VL-Embedding-8B GPU=0 PORT=8000 bash examples/qwen3_vl_embedding_metax/launch.sh [--dry-run]'
    exit 0
fi
if (( $# > 1 )) || [[ $# == 1 && $1 != --dry-run ]]; then
    echo "Expected --help, --dry-run or no arguments" >&2
    exit 2
fi
: "${MODEL_DIR:?Set MODEL_DIR to a local Qwen3-VL-Embedding-8B checkpoint}"
GPU=${GPU:-0}
PORT=${PORT:-8000}
[[ $GPU =~ ^(0|[1-9][0-9]*)$ ]] || { echo "Select one GPU" >&2; exit 2; }
if [[ ! $PORT =~ ^[1-9][0-9]{0,4}$ ]] || (( PORT > 65535 )); then
    echo "Expected a TCP port between 1 and 65535" >&2
    exit 2
fi
if [[ ${1:-} != --dry-run && ! -r "$MODEL_DIR/config.json" ]]; then
    echo "Cannot read MODEL_DIR/config.json" >&2
    exit 2
fi

export MACA_VISIBLE_DEVICES="$GPU" CUDA_VISIBLE_DEVICES="$GPU"
export VLLM_USE_V2_MODEL_RUNNER=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ ${E1_PRESET:-text} == native ]]; then
    export VLLM_PLUGINS=metax,metax_attn_backends,metax_enhanced_model,metax_out_of_tree
else
    export GEMS_VENDOR=metax VLLM_PLUGINS=fl
    export USE_FLAGGEMS=1 VLLM_FL_USE_FLAGGEMS_VLLM=1 USE_FLAGTUNE=0
    export VLLM_FL_PREFER_ENABLED=1 VLLM_FL_PREFER=flagos VLLM_FL_OOT_ENABLED=1
    export VLLM_FL_QWEN3_VL_EMBEDDING_E1=1
    unset VLLM_FL_FLAGOS_BLACKLIST VLLM_FL_FLAGOS_BLACKLIST_APPEND
    export VLLM_FL_FLAGOS_WHITELIST=add,sub,copy_,fill_scalar_,fill_tensor_,cumsum,cumsum_out,gather,index,index_select,vector_norm,clamp_min,true_divide,true_divide_out
fi
graph=$(python3 -B - <<'PY'
import json
print(json.dumps({
    "cudagraph_mode": "PIECEWISE",
    "cudagraph_capture_sizes": [1, 2, 4, *range(8, 257, 8), *range(272, 513, 16)],
    "max_cudagraph_capture_size": 512,
    "cudagraph_mm_encoder": False,
}, separators=(",", ":")))
PY
)
# Use the measured processor budget only on the E1 reproduction path.
# All evaluation batches contain text, including the chat benchmarks.
name=Qwen3-VL-Embedding-8B
mm=(--limit-mm-per-prompt '{"image":0,"video":0}')
case ${E1_PRESET:-text} in
    text) ;;
    archive|retrieval|native)
        mm=(--limit-mm-per-prompt '{"image":2,"video":1}'
            --mm-processor-kwargs '{"min_pixels":4096,"max_pixels":802816,"max_frames":8}')
        if [[ $E1_PRESET == retrieval ]]; then name=Qwen/$name; fi ;;
    *) echo 'E1_PRESET must be text, archive, retrieval or native' >&2; exit 2 ;;
esac
cmd=(python3 -m vllm.entrypoints.cli.main serve "$MODEL_DIR"
     --host 127.0.0.1 --port "$PORT" --served-model-name "$name"
     --runner pooling --convert embed --dtype bfloat16 --kv-cache-dtype auto
     --tensor-parallel-size 1 --block-size 16 --max-model-len 73728
     --max-num-seqs 512 --max-num-batched-tokens 2048 --seed 0
     --enable-chunked-prefill --no-enable-prefix-caching
     "${mm[@]}" --compilation-config "$graph")
if [[ -n ${E1_TRACE_DIR:-} ]]; then
    conf=$(python3 -B - "$E1_TRACE_DIR" <<'PYTHON'
import json
import sys
print(json.dumps(dict(profiler="torch", torch_profiler_dir=sys.argv[1],
                      torch_profiler_with_stack=False,
                      torch_profiler_record_shapes=True, ignore_frontend=True)))
PYTHON
)
    cmd+=(--profiler-config "$conf")
fi
if [[ ${1:-} == --dry-run ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi
exec "${cmd[@]}"
