#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Fetch the same three public build inputs on any connected host.
# Copy only these files to examples/hy4_c550/sources/ in the PR checkout for a networkless RUN.
set -euo pipefail
action=${1:-fetch}
dest=${2:?Usage: sources.sh fetch|check DESTINATION}
flagcx=44c8d78b5942579f4b8af1431df2707d34567eea
json=a0e9fb1e638cfbb5b8b556b7c51eaa81977bad48
operators=3450a1c303cb7061fdf3cba546b566f192603271
fetch() {
    curl -fsSL --proto '=https' --retry 2 --max-time 300 "https://codeload.github.com/$1/tar.gz/$2" -o "$3"
}
if command -v shasum >/dev/null; then verify=(shasum -a 256); else verify=(sha256sum); fi
case "$action" in
    fetch)
        mkdir -m 700 -- "$dest"
        cd "$dest"
        fetch flagos-ai/FlagCX "$flagcx" src.tgz
        fetch flagos-ai/FlagGems-vllm "$operators" operators.tgz
        if ! curl -fsSL --proto '=https' --max-time 30 \
            "https://raw.githubusercontent.com/nlohmann/json/$json/single_include/nlohmann/json.hpp" -o json.hpp; then
            fetch nlohmann/json "$json" header.tgz
            actual=$("${verify[@]}" header.tgz | cut -d " " -f1)
            [[ $actual = ef6eed4de951a98378f09631285625b174e04088ef5335c1ee3d1310a8334d0e ]]
            tar -xzOf header.tgz "json-$json/single_include/nlohmann/json.hpp" > json.hpp
            rm -f header.tgz
        fi
        ;;
    check) cd "$dest";;
    *) echo 'Use fetch or check' >&2; exit 2;;
esac
"${verify[@]}" -c <<'CHECK'
cf9757000cda1ab733bc636e3aa2a494c98a9421daeda7e71faed14d63ad935a  src.tgz
44b4cba46af923a0f00bef52b6291d7d2ea37f32f5bafce4648a33e24c1ab874  json.hpp
3aab43f5d8e6f77ee063533d9cdb5e04aec81a7c91bad5a7b1aeb744370e9fa1  operators.tgz
CHECK
