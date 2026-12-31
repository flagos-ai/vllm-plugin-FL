#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Dedicated vendor reference for the short PD operator comparison.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
action=${1:?Usage: native_container.sh image|prepare|check GPU|create|worker|ready|capture|collect|stop}
shift
image=$(awk '$1=="FROM" {print $2}' "$here/Dockerfile.native")
[[ $image =~ ^harbor\.baai\.ac\.cn/flagrelease-public/metax-plugin-0\.32\.0@sha256:[a-f0-9]{64}$ ]]
if [[ $action == image ]]; then echo "$image"; exit 0; fi
home=${NATIVE_HOME:?Set NATIVE_HOME to an absolute, dedicated directory}
[[ $home = /* && $home != *:* && $home != *,* ]]
inputs=(Dockerfile.native native.sh requirements-native.txt native_check.py native_logits.py)
if [[ $action == prepare ]]; then
    # Keep the new environment on the data volume. Never mutate a running service.
    [[ ! -e $home && ! -L $home ]]
    mkdir -m 700 "$home"
    mkdir "$home"/{conda,native,tmp,home}
    (cd "$here"; sha256sum "${inputs[@]}" > "$home/inputs.sha256"; cp "${inputs[@]}" "$home/native/")
    docker run --rm --init --pull=never --network none --read-only --log-driver=none \
        -v "$home/conda:/target" --entrypoint /bin/bash "$image" -c 'cp -a /opt/conda/. /target/'
    docker run --rm --init --pull=never --network host --log-driver=none \
        -v "$home/conda:/opt/conda" -v "$home/native:/opt/native" \
        -v "$home/tmp:/tmp" -v "$home/home:/root" \
        -e PYTHONNOUSERSITE=1 -e PYTHONPATH=/opt/vllm \
        -e "PIP_INDEX_URL=${NATIVE_INDEX:-https://pypi.org/simple}" \
        --entrypoint /bin/bash "$image" -ec \
        'export PATH=/opt/conda/bin:/flagos/bin:$PATH
         bash /opt/native/native.sh
         /opt/conda/bin/python -B /opt/native/native_check.py --self-test
         /opt/conda/bin/python -B /opt/native/native_logits.py --self-test' \
        > "$home/prepare.log" 2>&1 || { tail -30 "$home/prepare.log"; exit 1; }
    grep -F 'Native reference environment:' "$home/prepare.log"
    echo "$image" > "$home/prepared"
    exit 0
fi
[[ $(cat "$home/prepared") == "$image" ]]
(cd "$here"; sha256sum --quiet -c "$home/inputs.sha256")
(cd "$home/native"; sha256sum --quiet -c "$home/inputs.sha256")
runtime=(
    --pull=never --init --security-opt=no-new-privileges
    -v "$home/conda:/opt/conda:ro" -v "$home/native:/opt/native:ro"
    -v "$here:/glm:ro" -w /glm -e PYTHONNOUSERSITE=1
    -e PYTHONPATH=/opt/native/site:/opt/vllm:/glm:/opt/native
    -e "VLLM_PLUGINS=metax,metax_attn_backends,metax_enhanced_model,metax_out_of_tree"
    -e USE_PRECOMPILED_KERNEL=1 -e VLLM_METAX_SUPPORTS_FP8=1
    -e VLLM_USE_V2_MODEL_RUNNER=0 -e VLLM_NO_USAGE_STATS=1 -e HF_HUB_OFFLINE=1
)
if [[ $action == check ]]; then
    gpu=${1:?Choose one assigned idle card}
    [[ $gpu =~ ^[0-7]$ ]]
    pci=$(mx-smi | awk -F'|' -v gpu="$gpu" '
        /MetaX C550/ {ok=(int($3)==gpu && $5~/^ *0%/); addr=$4; gsub(/ /,"",addr); next}
        ok && /MiB/ {split($4,m,"/"); if (m[1]+0<1200 && $5~/^ *Available/) print tolower(addr); ok=0}')
    [[ $pci =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]]
    devices=(--device /dev/mxcd)
    for f in "/sys/bus/pci/devices/$pci/drm/"{card[0-9]*,renderD[0-9]*}; do
        [[ -c /dev/dri/${f##*/} ]] && devices+=(--device "/dev/dri/${f##*/}")
    done
    [[ ${#devices[@]} -eq 6 ]]
    result=$(mktemp "$home/check.XXXXXXXX")
    docker run --rm "${runtime[@]}" --log-driver=none --network none --read-only \
        --tmpfs /tmp:exec,size=1g --tmpfs /root:exec,size=512m --shm-size 256m \
        "${devices[@]}" -e MACA_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES=0 \
        --entrypoint /bin/bash "$image" -ec '/opt/conda/bin/python -Bu /opt/native/native_check.py --device
                                     /opt/conda/bin/python -Bu /opt/native/native_logits.py --device
                                     exec /opt/conda/bin/python -Bu /glm/native_moe.py --device' \
        | tee "$result"
    sha256sum "$result" > "$home/probe.sha256"
    exit 0
fi
case "${ROLE:?set ROLE}" in p0|p1|d0|d1) ;; *) exit 2 ;; esac
[[ ${PROFILE:?set PROFILE} == short && ${RUN_ID:?set RUN_ID} =~ ^[a-z0-9][a-z0-9-]{0,39}$ ]]
run="${OUT:?set OUT}/$RUN_ID/$ROLE"
name="glm52-native-$RUN_ID-$ROLE"
if [[ $action == create ]]; then
    : "${P0_IP:?}" "${P1_IP:?}" "${D0_IP:?}" "${D1_IP:?}" "${WEIGHTS:?}"
    [[ $run = /* && $WEIGHTS = /* && ! -e $run && ! -L $run ]]
    sha256sum --quiet -c "$home/probe.sha256"
    python3 -B "$here/checkpoint.py" "$WEIGHTS"
    for node in /dev/dri /dev/mxcd /dev/infiniband; do test -e "$node"; done
    key="${ROLE^^}_IP"
    iface=${PD_IFACE:-inbond1}
    ip -4 -o addr show dev "$iface" | awk '{split($4,a,"/");print a[1]}' | grep -Fxq "${!key}"
    active=()
    for port in /sys/class/infiniband/*; do
        if grep -q 'ACTIVE' "$port/ports/1/state"; then active+=("$(basename "$port")"); fi
    done
    if [[ -z ${PD_HCA:-} ]]; then
        [[ ${#active[@]} -eq 4 ]] || { echo "Set PD_HCA" >&2; exit 1; }
        PD_HCA=$(IFS=,; echo "${active[*]}")
        if [[ $ROLE == d* ]]; then PD_HCA=${active[1]}; fi
    fi
    IFS=, read -ra ports <<< "$PD_HCA"
    for port in "${ports[@]}"; do
        grep -q 'ACTIVE' "/sys/class/infiniband/$port/ports/1/state"
    done
    mkdir -p "$OUT/$RUN_ID"
    mkdir "$run"
    mkdir "$run/logs" "$run/cache" "$run/home" "$run/tmp"
    mkdir "$run/logs/profile"
    docker run -d --rm "${runtime[@]}" --cap-add IPC_LOCK --name "$name" \
        --cidfile "$run/id" --label "org.flagos.glm52.native=$RUN_ID-$ROLE" \
        --no-healthcheck --network host --shm-size=100g --ulimit memlock=-1:-1 \
        --device /dev/dri --device /dev/mxcd --device /dev/infiniband \
        -v "$WEIGHTS:/models/GLM-5.2-W8A8-INT8:ro" -v "$run/logs:/var/log/glm52-pd" \
        -v "$run/cache:/var/cache/glm52-pd" -v "$run/tmp:/tmp" -v "$run/home:/root" \
        -e "P0_IP=$P0_IP" -e "P1_IP=$P1_IP" -e "D0_IP=$D0_IP" -e "D1_IP=$D1_IP" \
        -e "ROLE=$ROLE" -e PROFILE=short -e "PD_IFACE=$iface" \
        -e "PD_HCA=$PD_HCA" -e "PD_GID=${PD_GID:-3}" \
        --entrypoint /bin/bash "$image" -c 'exec sleep infinity'
    exit 0
fi
id=$(cat "$run/id")
[[ $id =~ ^[0-9a-f]{64}$ && $(docker inspect -f '{{.Id}}' "$name") == "$id" ]]
[[ $(docker inspect -f '{{index .Config.Labels "org.flagos.glm52.native"}}' "$id") == "$RUN_ID-$ROLE" ]]
case "$action" in
    worker)
        ( set -o noclobber; : > "$run/logs/$ROLE.log" )
        docker exec -d -w /glm "$id" bash -c \
            'exec /opt/conda/bin/python -Bu native_launch.py >> "/var/log/glm52-pd/$ROLE.log" 2>&1'
        ;;
    ready) docker exec -w /glm "$id" /opt/conda/bin/python -B native_evidence.py --ready ;;
    capture)
        [[ $ROLE == p0 ]]
        docker exec -w /glm "$id" /opt/conda/bin/python -Bu capture_native.py --run
        docker exec -w /glm "$id" /opt/conda/bin/python -B capture_native.py --verify /var/log/glm52-pd/coverage
        ;;
    collect) docker exec -w /glm "$id" /opt/conda/bin/python -B native_evidence.py ;;
    stop) docker stop -t 45 "$id" ;;
    *) echo "Unknown action: $action" >&2; exit 2 ;;
esac
