#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: bash prepare_batch.sh HEYEWUYUE_SUBMISSION NEW_BATCH_SOURCE_DIR" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source_dir=$(cd -- "$1" && pwd -P)
target_parent=$(cd -- "$(dirname -- "$2")" && pwd -P)
target="$target_parent/$(basename -- "$2")"
if [[ -e $target || -L $target ]]; then
    echo "Choose a new batch source directory: $target" >&2
    exit 2
fi

staging=$(mktemp -d "$target_parent/.minicpm-batch.XXXXXXXX")
trap 'rm -rf -- "$staging"' EXIT
for repo in vllm-plugin-FL FlagGems; do
    cp -R -- "$source_dir/$repo" "$staging/$repo"
done
patch --directory "$staging/vllm-plugin-FL" --batch --forward --fuzz=0 -p1 <"$here/prefill-32k.patch"
patch --directory "$staging/FlagGems" --batch --forward --fuzz=0 -p1 <"$here/prefill-mlp.patch"
mv -T --no-clobber -- "$staging" "$target"
test ! -e "$staging"
echo "Batch sources: $target"
