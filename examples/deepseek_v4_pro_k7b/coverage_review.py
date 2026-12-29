# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Create and check an evidence-based review of the K7b native function IDs.

Use "new" with the rank-0 trace file, its provenance folder, and verify.py
capture output. Fill the CSV after inspecting the GPU events and matching
their launch, caller, and source artifacts. Use "check" with the same paths.
A registered or merely compiled operator is not a confirmed execution.
"""

import argparse
import csv
import gzip
import json
import math
import re
from hashlib import sha256
from pathlib import Path

IDENTIFIERS = "3d899bf6b285c6b5b48e17a209972b2e80ae01c0b20ca17120767fe40da58010"
FIELDS = ["id", "function", "decision", "evidence", "window_sha256"]
DIGEST = re.compile(r"[a-f0-9]{64}")


def identifiers():
    raw = Path(__file__).with_name("native_functions.json").read_bytes()
    if sha256(raw).hexdigest() != IDENTIFIERS:
        raise ValueError("Changed native function map")
    functions = json.loads(raw)
    if set(functions) != set(map(str, range(1, 84))):
        raise ValueError("Unexpected native function IDs")
    return functions


def window(trace, provenance, requests):
    files = {}
    for phase in ("warmup", "capture"):
        raw = (requests / (phase + ".json")).read_bytes()
        rows = json.loads(raw)
        if sorted(r["index"] for r in rows) != list(range(64)):
            raise ValueError(f"Missing or repeated request IDs for {phase}")
        for row in rows:
            usage = row["usage"]
            if not DIGEST.fullmatch(row["response_sha256"]) or (
                usage["prompt_tokens"],
                usage["completion_tokens"],
            ) != (4096, 256):
                raise ValueError(f"Invalid {phase} response evidence")
        files[phase] = sha256(raw).hexdigest()
    # Keep memory bounded for multi-GB exports, and verify gzip CRC to EOF.
    digest = sha256()
    opener = gzip.open if trace.suffix == ".gz" else open
    found = False
    tail = b""
    with opener(trace, "rb") as src:
        while chunk := src.read(1024 * 1024):
            digest.update(chunk)
            head = tail + chunk
            found |= b'"traceEvents"' in head
            tail = head[-32:]
    if not found:
        raise ValueError("Missing Chrome trace event list")
    files["trace"] = digest.hexdigest()
    paths = list(provenance.glob("rank0-pid*.jsonl"))
    if len(paths) != 1:
        raise ValueError("Select the rank-zero provenance of one run")
    journal = paths[0]
    sources = set()
    pid = int(journal.stem.split("pid")[-1])
    with journal.open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["rank"] != 0 or event["pid"] != pid or event["arm"] != "E":
                raise ValueError("Inconsistent provenance producer")
            sources.add(event["evidence_kind"])
    if not {"worker_ready", "profile_start_modules", "loader_ready"} <= sources:
        raise ValueError("Incomplete worker and loader records")
    files["provenance"] = sha256(journal.read_bytes()).hexdigest()
    direct = provenance / "direct" / f"rank0-pid{pid}" / "window.json"
    data = direct.read_bytes()
    record = json.loads(data)
    if (
        record["pid"] != pid
        or record["rank"] != 0
        or not record["restored"]
        or record["errors"]
    ):
        raise ValueError("Incomplete or failed direct launch capture")
    files["direct"] = sha256(data).hexdigest()
    return sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def new(file, stamp):
    with file.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for key, name in identifiers().items():
            writer.writerow([key, name, "pending", "", stamp])


def check(file, stamp):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("Changed review header")
        rows = list(reader)
    functions = identifiers()
    if len(rows) != len(functions) or {r["id"] for r in rows} != set(functions):
        raise ValueError("Review every original ID exactly once")
    hits = []
    for row in rows:
        key = row["id"]
        if (
            None in row
            or row["function"] != functions[key]
            or row["window_sha256"] != stamp
            or row["decision"] not in {"hit", "miss", "mixed", "unknown"}
            or not (row["evidence"] or "").strip()
        ):
            raise ValueError(f"Missing evidence or incompatible review for ID {key}")
        if row["decision"] == "hit":
            hits.append(int(key))
    n = len(functions)
    required = math.ceil(n * 0.8)
    return {
        "reviewed_hits": sorted(hits),
        "total_ids": n,
        "coverage": len(hits) / n,
        "required_hits": required,
        "meets_threshold": len(hits) >= required,
        "window_sha256": stamp,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["new", "check"])
    p.add_argument(
        "--trace", required=True, type=Path, help="Rank-0 .pt.trace.json or .json.gz"
    )
    p.add_argument("--provenance", required=True, type=Path)
    p.add_argument("--requests", required=True, type=Path)
    p.add_argument("--review", required=True, type=Path)
    args = p.parse_args()
    stamp = window(args.trace, args.provenance, args.requests)
    if args.action == "new":
        new(args.review, stamp)
        print(
            "83 unreviewed IDs. Use hit, miss, mixed or unknown and give per-ID evidence."
        )
        return
    report = check(args.review, stamp)
    print(json.dumps(report, indent=2))
    if not report["meets_threshold"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
