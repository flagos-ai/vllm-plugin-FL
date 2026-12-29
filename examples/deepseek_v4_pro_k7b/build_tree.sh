#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
# Optional: after build.sh, build an independent image with the archived
# FlagTree revision. This does not change the default public image.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
public=${K7B_IMAGE:-fl-deepseek-v4-pro:k7b}
output=${K7B_TREE_IMAGE:-fl-deepseek-v4-pro:k7b-tree}
if [[ "$public" == "$output" ]]; then
    echo "Select a separate output tag with K7B_TREE_IMAGE" >&2
    exit 1
fi
base=$(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$public")
commit=$(git rev-parse --verify HEAD)
dir=examples/deepseek_v4_pro_k7b
if [[ ! "$base" =~ ^[a-f0-9]{40}$ ]] ||
   ! git diff --quiet "$base" "$commit" -- vllm_fl examples/deepseek_v4_pro_metax.py \
       "$dir/Dockerfile.public" "$dir/install_public.py" "$dir/public-releases.txt"; then
    echo "Run build.sh to prepare the matching public release first" >&2
    exit 1
fi
git archive "$commit" "$dir/Dockerfile.tree" "$dir/Dockerfile.tree.dockerignore" \
    "$dir/install_public.py" "$dir/compile_tree.py" |
    docker build --pull=false --file "$dir/Dockerfile.tree" \
        --build-arg "PUBLIC_IMAGE=$public" --build-arg "MAX_JOBS=${MAX_JOBS:-8}" \
        --build-arg "K7B_PYPI=${K7B_PYPI:-pypi}" \
        --label "org.opencontainers.image.revision=$commit" --tag "$output" -
echo "Use K7B_IMAGE=$output with serve.sh"
