#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Use the pinned runtime. Keep the public FGV revision ahead of editable
# distributions in the base. Never modify its provider source in place.
set -euo pipefail
cd "$(dirname "$0")/../.."
case ${1:-} in
    --all)
        # In a fresh C550 base image, optionally use pre-fetched sources.
        [[ $# -le 2 ]] || exit 2
        for dir in /opt/hy4-operators /opt/hy4-flagcx; do
            [[ ! -e $dir ]] || { echo "Found $dir. Use a fresh base container." >&2; exit 1; }
        done
        export PATH="/opt/conda/bin:$PATH" PYTHONNOUSERSITE=1
        if [[ $# == 2 ]]; then
            [[ -d $2 ]] || { echo "Missing source directory: $2" >&2; exit 1; }
            sources=$2
        else
            sources=examples/hy4_c550/sources
        fi
        bash examples/hy4_c550/install.sh --providers "$sources"
        # shellcheck source=examples/hy4_c550/runtime.sh
        source examples/hy4_c550/runtime.sh
        bash examples/hy4_c550/install.sh --plugin
        ;;
    --providers)
        sources=${2:?Expected the provider source directory}
        if [[ -d $sources ]]; then
            bash examples/hy4_c550/sources.sh check "$sources"
        else
            temp=$(mktemp -d)
            trap 'rm -rf -- "$temp"' EXIT
            sources=$temp/sources
            bash examples/hy4_c550/sources.sh fetch "$sources"
        fi
        bash examples/hy4_c550/build-flagcx.sh /opt/hy4-flagcx "$sources"
        dest=/opt/hy4-operators
        mkdir "$dest"
        tar --no-same-owner -xzf "$sources/operators.tgz" --strip-components=1 -C "$dest"
        test -s "$dest/src/flaggems_vllm/ops/fused_moe.py"
        python -B examples/hy4_c550/prepare_topk.py decode \
            "$sources/hy4_final_topk.py" "$dest/src/hy4_final_topk.py"
        python -B examples/hy4_c550/prepare_topk.py prefill \
            "$sources/hy4_final_prefill.py" "$dest/src/hy4_final_prefill.py"
        ;;
    --plugin)
        unset VLLM_VENDOR
        python -m pip install --no-index --no-cache-dir --no-deps --no-build-isolation --force-reinstall .
        python -B examples/hy4_c550/check.py --runtime
        ;;
    *) echo "Usage: $0 --all [INPUT_DIR] | --providers INPUT_DIR | --plugin" >&2; exit 2;;
esac
