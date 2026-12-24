#!/usr/bin/env bash
# FlagOS-Compressor 56c12eb, in a torch_npu environment with one visible NPU.
set -euo pipefail
src=${1:?Supply a Qwen4-35B-A3B source directory}
dst=${2:?Supply a new destination directory}
if [[ -e "$dst" ]]; then
    echo "Destination already exists: $dst" >&2
    exit 1
fi
layers='^model\.language_model\.layers\.[0-9]+\.(mlp\.(experts\.(gate_up_proj|down_proj)|shared_expert\.(gate_proj|up_proj|down_proj)\.weight)|self_attn\.[qkvo]_proj\.weight|linear_attn\.(in_proj_(qkv|z|a|b)|out_proj)\.weight)$'
python -m flagos_compressor.cli.main quantize \
    --input "$src" --output "$dst" --backend npu --device npu:0 \
    --bits 8 --activation-bits 8 --strategy channel --scale-dtype fp32 \
    --n-candidates 21 --select-name "$layers"
python -m flagos_compressor.cli.main validate --input "$dst"
python - "$dst" "$src" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
report = json.loads((root / "quantization_report.json").read_text())
op = report["ops"]["mse_int8_quant"]
if op["fallback"] or op["backends"] != {"npu": 31030}:
    raise RuntimeError(f"Unexpected placement or quantization coverage: {op}")
print(op)
# vLLM also reads AutoConfig from the separate tokenizer directory.
tokenizer = root / "tokenizer-compat"
if tokenizer.is_dir() and not (tokenizer / "config.json").exists():
    (tokenizer / "config.json").write_bytes((Path(sys.argv[2]) / "config.json").read_bytes())
PY
