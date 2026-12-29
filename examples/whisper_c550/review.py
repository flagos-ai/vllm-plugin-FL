# SPDX-License-Identifier: Apache-2.0
"""Validate paired traces and summarize per-operator evidence across both windows."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

OPS = json.loads(Path(__file__).with_name("operators.json").read_bytes())
WINDOWS = {"single": 1, "eight": 8}
HEADERS = ["id", "function", "single", "single_evidence", "eight", "eight_evidence"]


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root, traces, mode):
    results = {}
    seen = set()
    for label, count in WINDOWS.items():
        folder = root / label
        proof = json.loads((folder / "proof.json").read_bytes())
        if proof.get("mode", "external") not in (mode, "external"):
            raise ValueError(f"Expected {mode} profile output")
        file = (traces / proof["file"]).resolve(strict=True)
        if not file.is_relative_to(traces.resolve()) or digest(file) != proof["sha256"]:
            raise ValueError(f"Trace not found or changed: {label}")
        if proof["sha256"] in seen:
            raise ValueError("One trace cannot support two capture windows")
        seen.add(proof["sha256"])
        receipts = folder / "responses.json"
        if digest(receipts) != proof["responses"] or proof["count"] != count:
            raise ValueError(f"Invalid capture manifest: {label}")
        xs = json.loads(receipts.read_bytes())
        indices = [14] if label == "single" else range(8)
        expected = {f"1089-134686-{i:04}.wav" for i in indices}
        if set(xs) != expected:
            raise ValueError(f"Invalid batch count: {label}")
        for name, row in xs.items():
            if (
                Path(name).name != name
                or digest(folder / name) != row["sha256"]
                or not row["text"].strip()
                or not row["usage"]
            ):
                raise ValueError(f"Incorrect audio digest or transcript: {name}")
        results[label] = xs
    return results, seen


def check(rows):
    if len(rows) != len(OPS) or {r["id"]: r["function"] for r in rows} != OPS:
        raise ValueError("Expected the 37 unique reference IDs")
    hits = set()
    for row in rows:
        outcomes = set()
        for window in WINDOWS:
            decision = row[window]
            if (
                decision not in ("hit", "miss", "mixed", "unknown", "n/a")
                or not (row[window + "_evidence"] or "").strip()
            ):
                raise ValueError(
                    "Attach trace evidence for each window, including exclusions"
                )
            if decision != "n/a":
                outcomes.add(decision)
        if not outcomes:
            raise ValueError("No applicable window for ID " + row["id"])
        if outcomes == {"hit"}:
            hits.add(int(row["id"]))
    # ID 19 requires evidence for all fill dtypes. Also publish a lower bound.
    lower = len(hits - {19})
    return dict(
        hits=sorted(hits),
        total=len(OPS),
        coverage=len(hits) / len(OPS),
        excluding_fill=lower / len(OPS),
        passed=len(hits) / len(OPS) >= 0.8,
    )


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use hit, miss, mixed, unknown or n/a with per-window evidence. Only full hits in all applicable windows count.",
    )
    p.add_argument("phase", choices=["new", "check"])
    p.add_argument("--candidate", required=True, type=Path)
    p.add_argument("--candidate-traces", required=True, type=Path)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--reference-traces", required=True, type=Path)
    p.add_argument("--csv", required=True, type=Path)
    args = p.parse_args()
    if (
        args.reference.resolve() == args.candidate.resolve()
        or args.reference_traces.resolve() == args.candidate_traces.resolve()
    ):
        p.error("Use separate native and FL capture directories")
    reference, original = verify(args.reference, args.reference_traces, "native")
    candidate, rerun = verify(args.candidate, args.candidate_traces, "profile")
    if original & rerun:
        p.error("Native and FL profiles must be separate captures")
    if reference != candidate:
        p.error("Transcripts, token usage or audio digests differ")
    if args.phase == "new":
        with args.csv.open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(HEADERS)
            for idx, fn in OPS.items():
                writer.writerow([idx, fn, "pending", "", "pending", ""])
    else:
        with args.csv.open(newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != HEADERS:
                p.error("Unexpected CSV columns")
            report = check(list(reader))
        print(json.dumps(report))
        if not report["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
