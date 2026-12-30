#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Download once on a connected machine; each worker also verifies the four files.
set -euo pipefail
mode=$1
dest=${2:?Usage: sources.sh fetch|check DEST}
fetch() {
    curl --fail --location --silent --show-error --proto '=https' --retry 3 \
        --max-time 360 "$1" -o "$2"
}
case "$mode" in
    fetch)
        mkdir -m 700 -- "$dest"
        cd "$dest"
        base=https://codeload.github.com/flagos-ai
        fetch "$base/vllm-plugin-FL/tar.gz/4d4645b33627f0859e4b2d0be319bedc4562932d" plugin.tar.gz
        fetch "$base/FlagGems/tar.gz/f89952b8afd1fdbf44e99265ec7835c3aa2bb532" gems.tar.gz
        fetch "$base/FlagCX/tar.gz/84a317d26b2acce92b208d86dfb1b2e1420f63d4" cx.tar.gz
        fetch https://raw.githubusercontent.com/nlohmann/json/a0e9fb1e638cfbb5b8b556b7c51eaa81977bad48/single_include/nlohmann/json.hpp json.hpp
        ;;
    check) cd "$dest" ;;
    *) echo 'Use fetch or check' >&2; exit 2 ;;
esac
if command -v shasum >/dev/null; then verify=(shasum -a 256); else verify=(sha256sum); fi
"${verify[@]}" -c <<'SHA256'
199d2032387773655318966279d590d697b4f82dec5c0ddad92d508185dba03d  plugin.tar.gz
5a6208886ae36bb0c69e25bcbba743ef65fd89c256b727697d671ec49f542974  gems.tar.gz
e8c30089d274aede8d7a72cedf0a104b0be1af3b748aab4d3f8b49e0c2a5489a  cx.tar.gz
44b4cba46af923a0f00bef52b6291d7d2ea37f32f5bafce4648a33e24c1ab874  json.hpp
SHA256
