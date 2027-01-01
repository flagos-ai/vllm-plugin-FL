#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
# Apply the Dockerfile.public installation in a fresh, disposable base container.
set -euo pipefail
case ${1:-} in
    --help)
        echo 'Usage: bash install.sh [--offline /absolute/verified/packages]'
        echo 'Use a fresh Docker container from the COMPILER_IMAGE in Dockerfile.public.'
        exit 0 ;;
    --offline) [[ $# == 2 && $2 = /* && -d $2 ]] || exit 2 ;;
    *) [[ $# == 0 ]] || exit 2 ;;
esac
if [[ ! -f /.dockerenv || ! -x /opt/conda/bin/python || -e /opt/k7b-src ]]; then
    echo "Run install.sh only inside a fresh public C550 base container." >&2
    exit 1
fi
cd "$(dirname "$0")/../.."
export PATH="/opt/conda/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export K7B_PYPI="${K7B_PYPI:-tuna}"
unset VLLM_VENDOR
K7B_IMAGE_BUILD=1 /opt/conda/bin/python -B examples/deepseek_v4_pro_k7b/install_public.py "$@"
export PYTHONPATH=/opt/k7b-src/FlagGems/src:/opt/k7b-src/FlagGems-vllm/src
SETUPTOOLS_SCM_PRETEND_VERSION=0.4.0.dev0 python -m pip install \
    --no-deps --no-index --no-build-isolation -e .
python -B examples/deepseek_v4_pro_metax.py --mode k7b --prepare-only --profile short \
    --model /model --master-addr localhost --node-ip localhost --node-rank 0
