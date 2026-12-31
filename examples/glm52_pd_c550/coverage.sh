#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Keep capture opt-in. Neither benchmark nor evaluation uses this wrapper.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
arm=${1:?Usage: coverage.sh flagos|native capture|collect|export}
case $arm in flagos|native) ;; *) exit 2 ;; esac
case ${ROLE:?set ROLE} in p0|p1|d0|d1) ;; *) exit 2 ;; esac
[[ ${PROFILE:?set PROFILE} == short && ${RUN_ID:?set RUN_ID} =~ ^[a-z0-9][a-z0-9-]{0,39}$ ]]
[[ ${OUT:?set OUT} = /* ]]
run="$OUT/$RUN_ID/$ROLE"
logs="$run/logs"
action=${2:?set action}
if [[ $action == export ]]; then
    # Host-only step. The services can be stopped once all four collects succeed.
    dst="$run/review/$arm"
    test -s "$logs/worker-evidence/summary.json"
    mkdir -p "$run/review"
    mkdir "$dst"
    cp -R "$logs/worker-evidence" "$dst/$ROLE"
    if [[ $ROLE = p0 ]]; then cp -R "$logs/coverage" "$dst/coverage"; fi
    if [[ $ROLE = *0 ]]; then
        side=P
        options=()
        if [[ $ROLE = d0 ]]; then side=D; options=(--require-graph-replay); fi
        shopt -s nullglob
        traces=("$logs"/profile/*rank0.*.pt.trace.json)
        [[ ${#traces[@]} -eq 1 ]]
        TMPDIR="$run" python3 -B extract_trace.py --role "$side" "${options[@]}" \
            --trace "${traces[0]}" --out "$dst/$side"
        if [[ $arm = flagos ]]; then
            python3 -B worker_evidence.py link --evidence "$dst/$ROLE" \
                --kernels "$dst/$side/kernel_time.csv" --out "$dst/$side/kernel_sources.json"
        fi
    fi
    printf 'Review files for %s under %s\n' "$ROLE" "$dst"
    exit 0
fi
case $action in
    capture) [[ $ROLE == p0 ]] ;;
    collect) ;;
    *) exit 2 ;;
esac
if [[ $arm = native ]]; then exec bash native_container.sh "$action"; fi
id=$(cat "$run/id")
[[ $id =~ ^[0-9a-f]{64}$ ]]
[[ $(docker inspect -f '{{.Id}}' "glm52-$RUN_ID-$ROLE") = "$id" ]]
[[ $(docker inspect -f '{{index .Config.Labels "org.flagos.glm52.run"}}' "$id") = "$RUN_ID-$PROFILE-$ROLE" ]]
if [[ $action = capture ]]; then
    docker exec -w /glm "$id" /opt/conda/bin/python -Bu capture_coverage.py --run
    docker exec -w /glm "$id" /opt/conda/bin/python -B capture_coverage.py --verify /var/log/glm52-pd/coverage
else
    bash container.sh verify --requests 130
    docker exec -w /glm "$id" /opt/conda/bin/python -B worker_evidence.py collect
fi
