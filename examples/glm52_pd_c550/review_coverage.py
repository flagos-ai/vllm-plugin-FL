# SPDX-License-Identifier: Apache-2.0
"""Reconcile two reviewed GLM-5.2 PD operator inventories.

The reviewer supplies functional identities and attribution evidence. Trace
rows, call counts and GPU time never define the coverage denominator.
"""

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from native_check import OP_SHA256, PACKAGES, PLUGINS
from native_moe import ALIGNMENT

HERE = Path(__file__).resolve().parent
ARMS = ("native", "flagos")
ROLES = ("P", "D")
GROUP = (
    "arm",
    "role",
    "trace",
    "kernel_name",
    "operator_name",
    "attribution",
    "kernel_call_count",
    "kernel_time_us",
    "graph_calls",
    "graph_node_calls",
)
FIELDS = ("id", *GROUP, "type", "identity", "implementation", "basis", "proof")
OWNERS = {"FlagGems", "FlagGems-vllm", "FlagTree", "FlagCX"}
# The native service must use its own vendor stack. These settings describe
# the request and the model, not the software component under evaluation.
COMMON = {
    "hardware": "C550",
    "model": "GLM-5.2-W8A8-INT8",
    "weights": "W8A8",
    "main_kv": "BF16",
    "indexer": "FP8",
    "gpu_memory_utilization": 0.93,
    "kv_cache_memory_bytes": [7500000000, 15200000000],
    "block_size": 64,
    "max_model_len": 67584,
    "tp": [16, 16],
    "pp": [1, 1],
    "max_sequences": [25, 32],
    "decode_admission": 32,
    "graphs": [[1, 14, 25], [1, 14, 32]],
    "graph_mode": "FULL_DECODE_ONLY",
    "prefix_caching": False,
    "requests": 64,
    "concurrency": 64,
    "input_tokens": 4096,
    "output_tokens": 1024,
    "temperature": 0,
    "ignore_eos": True,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def groups(root, arm, role):
    path = root / arm / role
    meta = read(path / "summary.json")
    require(meta["rank"] == 0 and meta["role"] == role, f"{path}: wrong rank or role")
    require(
        not meta["reported_event_loss"] and not meta["capture_setup_calls"],
        f"{path}: check event loss and graph construction",
    )
    if role == "D":
        require(
            meta["kernels_correlated_to_replay"] > 0, f"{path}: no decode graph replay"
        )
    for file, key in [
        (path / "kernel_time.csv", "kernel_time_sha256"),
        (path / "evidence.csv.gz", "evidence_sha256"),
        (HERE / "extract_trace.py", "extractor_sha256"),
    ]:
        require(sha(file) == meta[key], f"Digest mismatch: {file}")
    require(
        re.fullmatch("[0-9a-f]{64}", meta["sha256"]), f"{path}: invalid trace digest"
    )
    calls, duration = 0, Decimal(0)
    for row in rows(path / "kernel_time.csv"):
        n, us = int(row["kernel_call_count"]), Decimal(row["kernel_time_us"])
        require(
            row["role"] == role and n > 0 and us.is_finite() and us >= 0,
            f"Invalid group in {path}",
        )
        calls += n
        duration += us
        row.update(arm=arm, trace=meta["sha256"])
        raw = json.dumps([row[k] for k in GROUP]).encode()
        yield {"id": hashlib.sha256(raw).hexdigest()[:24], **row}
    require(
        calls > 0
        and calls == meta["kernels"]
        and duration == Decimal(meta["kernel_time_us"]),
        f"{path}: inconsistent kernel totals",
    )


def inventory(root, arms):
    entries = {}
    traces = set()
    for arm in arms:
        for role in ROLES:
            found = set()
            for row in groups(root, arm, role):
                require(row["id"] not in entries, "Duplicate kernel group")
                found.add(row["trace"])
                entries[row["id"]] = row
            require(
                len(found) == 1 and traces.isdisjoint(found), "Empty or repeated trace"
            )
            traces.update(found)
    return entries


def template(entries, path):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(entries.values())


def proof(root, name, sources):
    """Keep the evidence local and bind the review to the actual file."""
    base = (root / "proof").resolve()
    file = (base / name).resolve()
    require(
        not Path(name).is_absolute()
        and file.is_relative_to(base)
        and file.is_file()
        and file.stat().st_size > 0,
        f"Missing proof: {name}",
    )
    if name not in sources:
        sources[name] = sha(file)


def check_workers(folder, manifest, plugin):
    """Bind a trace to the two TP groups that served this one request window."""
    worker_hashes = {}
    for stage in ROLES:
        for host in (0, 1):
            role = stage.lower() + str(host)
            path = folder / role / "summary.json"
            info = read(path)
            require(
                info["role"] == role
                and info["profile"] == "short"
                and (
                    info["requests_per_rank"] == 130
                    if plugin
                    else (
                        info.get("requests_per_rank") is None
                        and info["operator_sha256"] == OP_SHA256
                    )
                ),
                f"Unexpected deployment on {role}",
            )
            ranks = info["workers"]
            require(
                sorted(w["rank"] for w in ranks) == list(range(8 * host, 8 * host + 8))
                and len({w["pid"] for w in ranks}) == 8,
                f"Invalid TP workers on {role}",
            )
            require(
                0
                < max(w["started_at"] for w in ranks)
                < min(w["stopped_at"] for w in ranks),
                f"Disjoint profiling intervals on {role}",
            )
            for w in ranks:
                require(
                    w["capture"] is (w["rank"] == 0)
                    and (
                        (w["plugins"] == "fl" and w["handoffs"] == 130)
                        if plugin
                        else (
                            w.get("handoffs") is None
                            and w["plugins"].split(",") == PLUGINS
                            and w["versions"] == PACKAGES
                            and w["kv_connector"] == "MooncakeConnector"
                            and w["indexer_kv_dtype"] == "fp8"
                            and w["indexer_cache_count"] > 0
                            and w["moe_alignment"] == ALIGNMENT
                            and w["forbidden"] == []
                            and w["libs"] == []
                        )
                    ),
                    f"{role}: wrong backend, handoffs or profiler",
                )
            if host == 0:
                require(
                    info["trace"]["sha256"] == manifest["traces"][stage],
                    f"Wrong {stage} trace",
                )
            else:
                require(info["trace"] is None, f"Unexpected {role} trace")
            if plugin:
                for name, field in [
                    ("compile.tgz", "archive_sha256"),
                    ("cache.json", "sha256"),
                ]:
                    require(
                        sha(path.parent / name) == info["cache"][field],
                        f"{role}: changed cache evidence",
                    )
            worker_hashes[role] = sha(path)
    return worker_hashes


def configuration(arm):
    if arm == "native":
        source = (HERE / "Dockerfile.native").read_text()
        image = re.search(r"^FROM (\S+)$", source, re.M)[1]
        return dict(
            image=image,
            vllm=PACKAGES["vllm"],
            plugin=PACKAGES["vllm-metax"],
            flagos=False,
            operator_library=OP_SHA256,
        )
    image = re.search(r"^image=(\S+)$", (HERE / "container.sh").read_text(), re.M)[1]
    return dict(image=image, vllm="0.24.0+empty", plugin="fl", flagos=True)


def draft(root, arm, output):
    folder = root / arm
    data = dict(
        **COMMON,
        **configuration(arm),
        checkpoint=sha(HERE / "checkpoint.json"),
        traces={k: read(folder / k / "summary.json")["sha256"] for k in ROLES},
        run="",
        driver="",
        proof="",
        reviewed=False,
    )
    check_workers(folder, data, arm == "flagos")
    with output.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")


def check_pair(root, sources):
    """Validate both deployment records and the measured client receipts."""
    from capture_coverage import verify_receipts
    from capture_native import verify_native

    deployments = {}
    seen = set()
    for arm in ARMS:
        folder = root / arm
        manifest = read(folder / "deployment.json")
        for key, value in {**COMMON, **configuration(arm)}.items():
            # For example, true must not be accepted as an integer setting.
            require(
                json.dumps(manifest[key]) == json.dumps(value), f"{arm}: check {key}"
            )
        require(
            manifest["checkpoint"] == sha(HERE / "checkpoint.json"), "Wrong checkpoint"
        )
        require(
            manifest["run"] and manifest["run"] not in seen,
            "Expected two independent runs",
        )
        seen.add(manifest["run"])
        require(
            manifest["reviewed"] is True,
            "Review the deployment against its source logs",
        )
        require(
            all(manifest[k].strip() for k in ("image", "driver", "vllm", "plugin")),
            f"{arm}: missing environment",
        )
        proof(root, manifest["proof"], sources)
        if arm == "native":
            verified = verify_native(folder / "coverage")
            requests = verified["summary"]
            native = verified["native"]
            require(
                native["transactions"] == 130 and native["decode_admission"] == 32,
                "Wrong Mooncake window",
            )
        else:
            requests = verify_receipts(folder / "coverage")
        counters = requests["capture"]["delta"]["d"]
        for role in ROLES:
            meta = read(folder / role / "summary.json")
            require(
                manifest["traces"][role] == meta["sha256"], "Wrong deployment trace"
            )
        deployments[arm] = dict(
            settings=manifest,
            workers=check_workers(folder, manifest, arm == "flagos"),
            receipts=sha(folder / "coverage" / "summary.json"),
            external=counters["external_kv_transfer"],
            local=counters["local_compute"],
            inputs=requests["capture"]["prompt_sha256"],
            inventories={r: sha(folder / r / "summary.json") for r in ROLES},
        )
    deployments["native"]["mooncake"] = native
    require(
        deployments["native"]["receipts"] != deployments["flagos"]["receipts"],
        "Reused receipts",
    )
    for key in ("inputs", "external", "local"):
        require(
            deployments["flagos"][key] == deployments["native"][key],
            f"Unmatched measured batch: {key}",
        )
    return deployments


def reconcile(root, entries, annotations, sources):
    """Require one disposition per source row. A fusion needs one row per identity."""
    visited = set()
    types = {}
    native = defaultdict(lambda: defaultdict(list))
    plugin = defaultdict(lambda: defaultdict(list))
    unresolved, extra = [], []
    mappings = defaultdict(list)
    for row in annotations:
        key = row["id"]
        require(
            key in entries and all(row[k] == entries[key][k] for k in GROUP),
            f"Edited or unknown source group {key}",
        )
        identity, owner = row["identity"], row["implementation"]
        baseline = row["arm"] == "native"
        require(
            row["basis"].strip() and row["type"].strip(), f"{key}: missing rationale"
        )
        proof(root, row["proof"], sources)
        require(
            identity
            and identity == identity.strip()
            and (key, identity) not in visited,
            f"{key}: empty or duplicate identity",
        )
        visited.add((key, identity))
        require(
            owner
            in (
                {"native", "unknown"}
                if baseline
                else OWNERS | {"fallback", "extra", "unknown"}
            ),
            f"{key}: unsupported attribution",
        )
        if owner == "unknown":
            unresolved.append(key)
        if owner == "extra":
            require(identity == "-", f"{key}: extra must not have a native identity")
            extra.append(key)
        require(
            identity != "-" or owner in {"extra", "unknown"},
            "Missing normalized identity",
        )
        if identity != "-":
            require(
                types.setdefault(identity, row["type"]) == row["type"],
                "Conflicting types",
            )
        if key in mappings:
            require(
                not baseline
                and owner in OWNERS
                and all(prev["implementation"] == owner for prev in mappings[key]),
                f"{key}: invalid fusion mapping",
            )
        mappings[key].append(
            {k: row[k] for k in ("identity", "implementation", "basis", "proof")}
        )
        if identity != "-" and owner != "extra":
            (native if baseline else plugin)[identity][row["role"]].append((key, owner))
    require(set(mappings) == set(entries), "Missing kernel groups")
    require(
        not (plugin.keys() - native.keys()),
        "Map plugin-only work to extra with evidence",
    )
    require(native or unresolved, "No native functionality")
    results = []
    for name, expected in sorted(native.items()):
        mapped = plugin.get(name, {})
        unsupported = {
            r
            for r in expected
            if not any(owner in OWNERS for _, owner in mapped.get(r, []))
        }
        fallback = [
            k for items in mapped.values() for k, owner in items if owner == "fallback"
        ]
        disputed = [
            k
            for stages in (expected, mapped)
            for items in stages.values()
            for k, owner in items
            if owner == "unknown"
        ]
        if disputed:
            state = "unresolved"
        elif unsupported:
            state = "incomplete"
        elif fallback:
            state = "mixed"
        else:
            state = "covered"
        results.append(
            dict(
                identity=name,
                type=types[name],
                native=dict(expected),
                flagos=dict(mapped),
                status=state,
                missing_roles=sorted(unsupported),
                fallback=fallback,
            )
        )
    # Unknown groups can change both the denominator and the set of mixed functions.
    answer = dict(
        operators=results,
        extra=extra,
        unresolved=unresolved,
        fusions={k: v for k, v in mappings.items() if len(v) > 1},
        status="pending" if unresolved else "reviewed",
    )
    if not unresolved:
        total = len(native)
        hits = sum(x["status"] == "covered" for x in results)
        answer.update(
            denominator=total,
            numerator=hits,
            fraction=hits / total,
            required=(4 * total + 4) // 5,
            meets_threshold=5 * hits >= 4 * total,
        )
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("inventory")
    generate.add_argument("--arm", choices=ARMS)
    details = sub.add_parser("draft")
    details.add_argument("--arm", choices=ARMS, required=True)
    compare = sub.add_parser("compare")
    compare.add_argument("--review", type=Path, required=True)
    for p in (generate, compare, details):
        p.add_argument("--root", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "draft":
        draft(args.root, args.arm, args.out)
        return
    if args.command == "inventory":
        template(inventory(args.root, [args.arm] if args.arm else ARMS), args.out)
        return
    sources = {}
    deployments = check_pair(args.root, sources)
    entries = inventory(args.root, ARMS)
    report = reconcile(args.root, entries, rows(args.review), sources)
    report.update(
        deployments=deployments, review_sha256=sha(args.review), proof_sha256=sources
    )
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    if not report.get("meets_threshold"):
        raise SystemExit("Review incomplete or below 80%. See the saved report.")


if __name__ == "__main__":
    main()
