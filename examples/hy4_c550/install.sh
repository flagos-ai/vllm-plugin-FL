#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Use the pinned runtime. Keep the public FGV revision ahead of editable
# distributions in the base. Never modify its provider source in place.
set -euo pipefail
cd "$(dirname "$0")/../.."
case ${1:-} in
    --operators)
        commit=3450a1c303cb7061fdf3cba546b566f192603271
        dest=${2:?New destination for FlagGems-vllm}
        test ! -e "$dest"
        git clone --no-checkout --filter=blob:none https://github.com/flagos-ai/FlagGems-vllm.git "$dest"
        git -C "$dest" checkout --detach "$commit"
        test "$(git -C "$dest" rev-parse HEAD)" = "$commit"
        test -f "$dest/src/flaggems_vllm/ops/fused_moe.py"
        ;;
    --plugin)
        unset VLLM_VENDOR
        python -m pip install --no-deps --no-build-isolation --force-reinstall .
        python -B examples/hy4_c550/check.py --runtime
        ;;
    *) echo "Usage: $0 --operators NEW_DIR | --plugin" >&2; exit 2;;
esac
