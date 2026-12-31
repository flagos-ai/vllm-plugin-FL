# SPDX-License-Identifier: Apache-2.0
"""Record native TP registrations. Validate transfers separately via Mooncake."""

import argparse
import json
import math
import os
import re
import shlex
from pathlib import Path

import launch
import native_launch
import readiness
from native_check import OP_SHA256, PACKAGES, PLUGINS, require
from native_moe import ALIGNMENT
from worker_evidence import sha, trace_info, write


def verify_start(log, role, hosts):
    with (log / (role + ".log")).open(errors="replace") as f:
        text = f.read()
    expected = native_launch.native_args(role, hosts)
    require(shlex.join(expected) in text[:32768].splitlines(), "Wrong native launch")
    if role.endswith("0"):
        sizes = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", text)
        capacity = int(sizes[-1].replace(",", "")) if sizes else 0
        required = launch.CONFIG["short"]["router"][int(role.startswith("d"))]
        require(capacity >= required, f"{role}: KV capacity {capacity} < {required}")
        return capacity
    return None


def workers(log, role):
    first = 8 * int(role[1])
    ranks = range(first, first + 8)
    require(
        {p.name for p in log.glob("worker-*.jsonl")}
        == {f"worker-{rank}.jsonl" for rank in ranks},
        f"{role}: check worker IDs",
    )
    group = []
    for rank in ranks:
        path = log / f"worker-{rank}.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        require(len(records) == 2, f"Rank {rank}: missing or repeated profile")
        before, after = records
        require(
            before.pop("start") is True and after.pop("start") is False,
            f"Rank {rank}: unexpected profile order",
        )
        start, end = before.pop("time"), after.pop("time")
        require(
            before == after and 0 < start < end and math.isfinite(end),
            f"Rank {rank}: worker changed during capture",
        )
        require(
            before["role"] == role
            and before["rank"] == rank
            and before["local_rank"] == rank % 8
            and before["pid"] > 0
            and before["capture"] is (rank == 0)
            and before["plugins"].split(",") == PLUGINS
            and before["versions"] == PACKAGES
            and before["forbidden"] == []
            and before["libs"] == []
            and before["block_size"] == 64
            and before["indexer_kv_dtype"] == "fp8"
            and before["indexer_cache_count"] > 0
            and before["moe_alignment"] == ALIGNMENT
            and before["kv_connector"] == "MooncakeConnector"
            and before["engine_id"]
            == ("glm52-prefill" if role[0] == "p" else "glm52-decode"),
            f"Rank {rank}: unexpected runtime",
        )
        group.append(
            dict(**before, started_at=start, stopped_at=end, receipt_sha256=sha(path))
        )
    require(
        len({w["pid"] for w in group}) == 8
        and max(w["started_at"] for w in group) < min(w["stopped_at"] for w in group),
        f"{role}: missing workers or disjoint intervals",
    )
    return group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", action="store_true")
    args = parser.parse_args()
    role = os.environ["ROLE"]
    hosts = launch.addresses(os.environ)
    require(
        role in launch.ROLES and os.environ["PROFILE"] == "short",
        "Unexpected native profile",
    )
    if args.ready and role == "p0":
        readiness.wait(
            [f"http://{hosts['p0']}:9841", f"http://{hosts['d0']}:9842"], 2700
        )
    cap = verify_start(launch.LOG, role, hosts)
    if args.ready:
        print("Native worker command checked", role, cap)
        return
    # vLLM reports the token-source counters per engine, not per TP rank.
    result = dict(
        role=role,
        profile="short",
        capacity=cap,
        workers=workers(launch.LOG, role),
        trace=trace_info(role, launch.LOG),
        operator_sha256=sha(Path("/opt/native/site/mcoplib/_C.abi3.so")),
    )
    require(result["operator_sha256"] == OP_SHA256, "Wrong vendor library")
    folder = launch.LOG / "worker-evidence"
    folder.mkdir(mode=0o700)
    write(folder / "summary.json", result)
    print(role, "8 native worker receipts checked")


if __name__ == "__main__":
    main()
