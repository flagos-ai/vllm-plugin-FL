#!/bin/bash
# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# TEMPORARY H20 /dev/shm maintenance and verification helper.
# Remove this workflow and script after the runner-side root cause is fixed.
set -euo pipefail

mode="${1:-verify}"
case "$mode" in
  diagnose|maintain|verify) ;;
  *)
    echo "usage: $0 [diagnose|maintain|verify]" >&2
    exit 2
    ;;
esac

# /data is a host-mounted volume and survives a /dev/shm remount. Locking the
# directory itself avoids creating a lock file on the resource being repaired.
exec 9</data
if ! flock -n 9; then
  echo "another H20 /dev/shm maintenance run is already active"
  exit 0
fi

snapshot() {
  local label="$1"
  echo
  echo "=== ${label} $(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
  echo "runner=${RUNNER_NAME:-unknown} host=$(hostname)"
  df -h /dev/shm
  echo "shm_entries=$(find /dev/shm -xdev -maxdepth 1 -type f | wc -l)"
  du -xsh /dev/shm 2>/dev/null || true
  echo "--- open shm files ---"
  lsof +D /dev/shm 2>/dev/null | head -n 40 || true
  echo "--- sysv shared memory ---"
  ipcs -m 2>/dev/null || true
}

snapshot baseline

if [ "$mode" = diagnose ]; then
  echo "diagnose mode: no changes made"
  exit 0
fi

# Never remount or stress a node while another GPU workload is active. The
# check is deliberately conservative: a skip is safer than a false failure.
if command -v nvidia-smi >/dev/null 2>&1; then
  if ! compute_apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); then
    echo "nvidia-smi query failed; skipping maintenance"
    exit 0
  fi
  if [ -n "$compute_apps" ]; then
    echo "node is busy with GPU processes; skipping maintenance"
    echo "$compute_apps"
    exit 0
  fi
fi

shm_avail_kb=$(df -k --output=avail /dev/shm | tail -1 | tr -d ' ')
if [ "${shm_avail_kb:-0}" -lt 1048576 ]; then
  echo "available /dev/shm is smaller than 1GiB; mounting a private 32GiB tmpfs in this job container"
  mount -t tmpfs -o size=32g,mode=1777 tmpfs /dev/shm
else
  echo "/dev/shm has enough available capacity; no remount needed"
fi

snapshot after_maintenance

echo "=== shared-memory stress: 16 workers x 1000 multiprocessing locks ==="
stress_rc=0
python3 - <<'PY' || stress_rc=$?
import gc
import multiprocessing as mp
import os
import queue


def worker(index, results):
    locks = [mp.Lock() for _ in range(1000)]
    for lock in locks:
        lock.acquire()
        lock.release()
    results.put((index, os.getpid(), len(locks)))
    del locks
    gc.collect()


ctx = mp.get_context("fork")
results = ctx.Queue()
processes = [ctx.Process(target=worker, args=(index, results)) for index in range(16)]
failed = []
rows = []

try:
    for process in processes:
        process.start()
    for process in processes:
        process.join(180)
    failed = [process.exitcode for process in processes if process.exitcode != 0]
    for _ in processes:
        try:
            rows.append(results.get(timeout=5))
        except queue.Empty:
            break
finally:
    for process in processes:
        if process.is_alive():
            process.terminate()
        process.join(10)
    results.close()
    results.join_thread()

print(f"workers={len(processes)} completed={len(rows)} failed={failed}")
if failed or len(rows) != len(processes):
    raise SystemExit(1)
PY

snapshot after_stress

if [ "$stress_rc" -ne 0 ]; then
  echo "shared-memory stress failed with rc=${stress_rc}" >&2
  exit "$stress_rc"
fi

if [ "$mode" = verify ]; then
  echo "=== real H20 E2E regression ==="
  bash .github/scripts/nvidia/check.sh
  bash .github/scripts/nvidia/setup.sh
  python3 tests/run.py \
    --platform nvidia \
    --device h20 \
    --scope e2e \
    --stage nightly \
    --task inference \
    --cases '[{"model":"qwen3_6","case":"35b_a3b_tp2_eager"}]' \
    --output-dir test-results/h20-shm-debug
fi

snapshot final
