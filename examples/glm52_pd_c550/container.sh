#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Host-side control of one named, disposable GLM container per worker.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
image=harbor.baai.ac.cn/flagrelease-public/qwen3-vl-metax001-gems5.5.0-tree0.7.0-cxnone-plugin0.2.0-vllm0.24.0-sglangnone-sglangflnone-cp312-pt28-maca37-x64-3.8.1@sha256:8eea91662853b5df230c836a0ced54c31a0f138be11aeaafc30fb6bdc95b02af
cmd=${1:?Usage: container.sh image|create|install|worker|router|arm|wait|probe|bench|verify|stop}
shift
if [[ $cmd == image ]]; then echo "$image"; exit 0; fi
case "${ROLE:?set ROLE}" in p0|p1|d0|d1) ;; *) exit 2 ;; esac
case "${PROFILE:?set PROFILE}" in short|mid|long) ;; *) exit 2 ;; esac
[[ ${RUN_ID:?set RUN_ID} =~ ^[a-z0-9][a-z0-9-]{0,39}$ ]] || exit 2
name="glm52-$RUN_ID-$ROLE"
run="${OUT:?set OUT}/$RUN_ID/$ROLE"
label="org.flagos.glm52.run"
if [[ $cmd == create ]]; then
    : "${P0_IP:?}" "${P1_IP:?}" "${D0_IP:?}" "${D1_IP:?}" "${WEIGHTS:?}" "${SOURCES:?}"
    [[ $run = /* && $WEIGHTS = /* && $SOURCES = /* && ! -e $run ]] || {
        echo "Use absolute paths and a fresh output directory" >&2
        exit 1
    }
    bash "$here/sources.sh" check "$SOURCES"
    python3 -B "$here/checkpoint.py" "$WEIGHTS"
    for node in /dev/dri /dev/mxcd /dev/infiniband; do test -e "$node"; done
    key="${ROLE^^}_IP"
    iface=${PD_IFACE:-inbond1}
    ip -4 -o addr show dev "$iface" | awk '{split($4, a, "/"); print a[1]}' | grep -Fxq "${!key}"
    # The reference uses all four active ports for P and port 1 for D.
    declare -a active=()
    for port in /sys/class/infiniband/*; do
        if grep -q 'ACTIVE' "$port/ports/1/state"; then active+=("$(basename "$port")"); fi
    done
    if [[ -z ${PD_HCA:-} ]]; then
        [[ ${#active[@]} -eq 4 ]] || { echo "Set PD_HCA for this host" >&2; exit 1; }
        if [[ $ROLE = p* ]]; then PD_HCA=$(IFS=,; echo "${active[*]}"); else PD_HCA=${active[1]}; fi
    fi
    IFS=, read -ra ports <<< "$PD_HCA"
    if [[ $ROLE = *0 ]]; then
        PD_KV_LOW=${PD_KV_LOW:-${active[2]:-}}
        PD_KV_HIGH=${PD_KV_HIGH:-${active[1]:-}}
        : "${PD_KV_LOW:?Set the FlagCX port for local ranks 0-3}" "${PD_KV_HIGH:?Set the FlagCX port for local ranks 4-7}"
        ports+=("$PD_KV_LOW" "$PD_KV_HIGH")
    fi
    for port in "${ports[@]}"; do
        grep -q 'ACTIVE' "/sys/class/infiniband/$port/ports/1/state" || exit 1
    done
    mkdir -p "$OUT/$RUN_ID"
    mkdir -m 700 "$run"
    mkdir "$run/logs" "$run/cache"
    mkdir "$run/logs/profile"
    docker run -d --rm --init --security-opt=no-new-privileges --cap-add IPC_LOCK --pull=never --name "$name" --cidfile "$run/id" \
        --label "$label=$RUN_ID-$PROFILE-$ROLE" --no-healthcheck \
        --network host --shm-size=100g --ulimit memlock=-1:-1 \
        --device /dev/dri --device /dev/mxcd --device /dev/infiniband \
        --mount "type=bind,src=$WEIGHTS,dst=/models/GLM-5.2-W8A8-INT8,readonly" \
        --mount "type=bind,src=$here,dst=/glm,readonly" \
        --mount "type=bind,src=$SOURCES,dst=/sources,readonly" \
        --mount "type=bind,src=$run/logs,dst=/var/log/glm52-pd" \
        --mount "type=bind,src=$run/cache,dst=/var/cache/glm52-pd" \
        -e "P0_IP=$P0_IP" -e "P1_IP=$P1_IP" -e "D0_IP=$D0_IP" -e "D1_IP=$D1_IP" \
        -e "ROLE=$ROLE" -e "PROFILE=$PROFILE" -e "PD_IFACE=$iface" \
        -e "PD_KV_LOW=${PD_KV_LOW:-}" -e "PD_KV_HIGH=${PD_KV_HIGH:-}" \
        -e "PD_HCA=$PD_HCA" -e "PD_GID=${PD_GID:-3}" \
        --entrypoint /bin/bash "$image" -c 'exec sleep infinity'
    exit 0
fi
id=$(cat "$run/id")
[[ $id =~ ^[0-9a-f]{64}$ ]]
[[ $(docker inspect --format '{{.Id}}' "$name") = "$id" ]]
[[ $(docker inspect --format '{{index .Config.Labels "org.flagos.glm52.run"}}' "$id") = "$RUN_ID-$PROFILE-$ROLE" ]]
case "$cmd" in
    install)
        docker exec -w /glm "$id" bash install.sh "$ROLE" "$PROFILE" /sources \
            > "$run/logs/install.log" 2>&1 || { tail -60 "$run/logs/install.log"; exit 1; }
        tail -10 "$run/logs/install.log"
        ;;
    worker|router)
        if [[ $cmd = router && $ROLE != p0 ]]; then exit 2; fi
        log="$ROLE"
        if [[ $cmd = router ]]; then log=router; fi
        ( set -o noclobber; : > "$run/logs/$log.log" )
        docker exec -d -w /glm "$id" bash -c \
            'exec /opt/conda/bin/python -Bu launch.py "$1" >> "/var/log/glm52-pd/$2.log" 2>&1' _ "$cmd" "$log"
        ;;
    arm)
        [[ $ROLE == d* ]] && touch "$run/logs/hier-ar-accept-traffic"
        ;;
    wait|probe|verify)
        docker exec -w /glm "$id" /opt/conda/bin/python -Bu readiness.py "$cmd" "$@"
        ;;
    bench)
        [[ $ROLE == p0 ]]
        docker exec -w /glm "$id" /opt/conda/bin/python -Bu benchmark.py "$@"
        ;;
    stop) docker stop -t 45 "$id" ;;
    *) echo "Unknown action: $cmd" >&2; exit 2 ;;
esac
