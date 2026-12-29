#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Use the pinned runtime. Keep the public FGV revision ahead of editable
# distributions in the base. Never modify its provider source in place.
set -euo pipefail
cd "$(dirname "$0")/../.."
case ${1:-} in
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
        ;;
    --plugin)
        unset VLLM_VENDOR
        python -m pip install --no-index --no-cache-dir --no-deps --no-build-isolation --force-reinstall .
        python -B examples/hy4_c550/check.py --runtime
        ;;
    *) echo "Usage: $0 --providers INPUT_DIR | --plugin" >&2; exit 2;;
esac
