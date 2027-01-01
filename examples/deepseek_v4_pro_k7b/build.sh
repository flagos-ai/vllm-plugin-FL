#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
# Build only from the checked-out PR commit. No model path or test input is used.
# The optional --native mode uses an authorized vendor release.
# The optional archive paths should point to Docker-save exports of these
# exact images. They never become part of the git/docker source context.
set -euo pipefail
if [[ ${1:-} == --help ]]; then
    cat <<'HELP'
Run bash examples/deepseek_v4_pro_k7b/build.sh from the PR checkout.
This defaults to --public.
Public mode downloads pinned FlagGems sources, PyPI and MetaX packages into the 0.24 C550
toolchain and replaces vLLM with 0.28. No native container login required.
For an offline build with cached vendor 0.28 and FlagOS images, use --native.
Use an authorized MetaX account if cr.metax-tech.com requires login.
Official image selection: https://developer.metax-tech.com/llm-inference/vllmdocs/latest/getting_started/quick_start.html
Vendor release: cr.metax-tech.com/public-ai-release/maca/vllm-metax:0.28.0-maca.ai3.8.2.401-torch2.10-py312-ubuntu22.04-amd64
Checkpoint metadata: python3 examples/deepseek_v4_pro_k7b/checkpoint.py
Use --download with an absolute path only if authorized to obtain 1.66 TB.
Optional environment:
  METAX_IMAGE / FLAGOS_IMAGE / COMPILER_IMAGE   trusted local or mirror references
  METAX_ARCHIVE / FLAGOS_ARCHIVE / COMPILER_ARCHIVE   matching authorized Docker-save archives
  K7B_PYPI    pypi (default) or tuna for the same SHA-verified public packages
  K7B_IMAGE   output image tag (default fl-deepseek-v4-pro:k7b)
The manifest/config IDs are checked before building from the local images.
HELP
    exit 0
fi
if [[ $# -gt 1 ]]; then
    echo "Use build.sh [--public|--native] or build.sh --help" >&2
    exit 2
fi
case "${1:---public}" in
    --public) flavor=public ;;
    --native) flavor=native ;;
    *) echo "Unknown build mode. Run build.sh --help." >&2; exit 2 ;;
esac
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
recipe=examples/deepseek_v4_pro_k7b/Dockerfile
commit=$(git rev-parse --verify HEAD)
if [[ $flavor == public ]]; then recipe+=.public; fi
get_base() {
    set -e
    local key=$1 config=$2 public ref tarfile expected id tag
    public=$(git show "$commit:$recipe" | sed -n "s/^ARG ${key}_IMAGE=//p")
    expected=${public##*@}
    [[ $expected =~ ^sha256:[a-f0-9]{64}$ ]]
    ref="${key}_IMAGE"
    ref=${!ref:-$public}
    tarfile="${key}_ARCHIVE"
    tarfile=${!tarfile:-}
    if [[ -n $tarfile ]]; then
        [[ -s "$tarfile" ]] || { echo "Missing $key image archive" >&2; return 1; }
        docker load --input "$tarfile" >&2
        ref=$expected
        if ! docker image inspect "$ref" >/dev/null 2>&1; then
            ref=$config
            if ! docker image inspect "$ref" >/dev/null 2>&1; then
                echo "The $key archive did not supply the expected release" >&2
                return 1
            fi
        fi
    elif [[ $ref == "$public" ]] && ! docker image inspect "$ref" >/dev/null 2>&1; then
        # A prior offline load may have retained only tags and config IDs.
        if docker image inspect "$expected" >/dev/null 2>&1; then
            ref=$expected
        elif docker image inspect "$config" >/dev/null 2>&1; then
            ref=$config
        fi
    fi
    if ! docker image inspect "$ref" >/dev/null 2>&1; then
        if ! docker pull "$ref" >&2; then
            echo "Cannot access $ref. Use the official release account, an authorized mirror or ${key}_ARCHIVE. Run build.sh --help." >&2
            return 1
        fi
    fi
    id=$(docker image inspect --format '{{.Id}}' "$ref")
    if [[ $id != "$expected" && $id != "$config" ]]; then
        echo "Unexpected $key image: $id" >&2
        return 1
    fi
    # Match either Docker's manifest ID or its image-config ID. A local tag
    # avoids contacting the registry again when using offline Docker imports.
    tag="fl-k7b-base:${id#sha256:}"
    if docker image inspect "$tag" >/dev/null 2>&1; then
        [[ $(docker image inspect --format '{{.Id}}' "$tag") == "$id" ]] || return 1
    else
        docker image tag "$id" "$tag"
    fi
    echo "$tag"
}
options=(--network default --build-arg "K7B_PYPI=${K7B_PYPI:-pypi}")
if [[ $flavor == native ]]; then
    native=$(get_base METAX sha256:0bc5a58ee4c691503466787ba9f45410fbdd1f3e77fb2f1ce097edbd9da3c555)
    operators=$(get_base FLAGOS sha256:bb8098013eadb25ed4fc7eec4f29f641f3dc1a574a8f01ddbb33235a9545759e)
    options=(--network none --build-arg "METAX_IMAGE=$native" --build-arg "FLAGOS_IMAGE=$operators")
fi
compiler=$(get_base COMPILER sha256:590a7f7dd0481b8a61662dcbe6f2cb457df9c826c082eb9834d07af4827be14c)
git archive "$commit" LICENSE README.md setup.py pyproject.toml vllm_fl \
    examples/deepseek_v4_pro_metax.py examples/deepseek_v4_pro_k7b |
    docker build --pull=false "${options[@]}" \
        --build-arg "COMPILER_IMAGE=$compiler" \
        --label "org.opencontainers.image.revision=$commit" \
        --file "$recipe" --tag "${K7B_IMAGE:-fl-deepseek-v4-pro:k7b}" -
