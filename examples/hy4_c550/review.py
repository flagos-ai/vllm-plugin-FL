# SPDX-License-Identifier: Apache-2.0
"""Create or validate a manual review of the HY4 rank-0 runtime trace.

Use 'new review.csv' before reviewing traces. For each reference ID, use the
measured window only, excluding warm-up, tuning, compilation and graph capture.
Record evidence linking the event to the actual provider at that shape.
Use 'check review.csv' to count explicit hits. Validation cannot prove that
the reviewer's attribution is correct.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

FIELDS = ("id", "native_key", "decision", "evidence")
REFERENCE = Path(__file__).with_name("native.json")
REFERENCE_SHA256 = "45b71d8ba14425fa068d42599b1693177df7fe763f7d19bb2a14ba4826fc76bd"


def keys():
    data = REFERENCE.read_bytes()
    if hashlib.sha256(data).hexdigest() != REFERENCE_SHA256:
        raise ValueError("Changed rank-0 reference")
    rows = json.loads(data)
    if len(rows) != 65 or len(set(rows)) != len(rows):
        raise ValueError("Expected 65 distinct native keys")
    return {str(i): key for i, key in enumerate(rows, start=1)}


def new(path):
    inventory = keys()
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for item, key in inventory.items():
            writer.writerow([item, key, "pending", ""])


def check(path):
    pending = keys()
    hits = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != list(FIELDS):
            raise ValueError("Unexpected review header")
        for item, key, decision, evidence in reader:
            if pending.pop(item, None) != key:
                raise ValueError(f"Unknown, repeated or changed reference: {item}")
            if (
                decision not in ("hit", "miss", "mixed", "unknown")
                or not evidence.strip()
            ):
                raise ValueError(f"Unreviewed reference or missing evidence: {item}")
            if decision == "hit":
                hits.append(int(item))
    if pending:
        raise ValueError(f"Missing IDs: {sorted(pending)}")
    return dict(
        rank=0,
        reviewed=65,
        hits=sorted(hits),
        ratio=len(hits) / 65,
        threshold=52,
        meets_threshold=len(hits) >= 52,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("new", "check"))
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    if args.action == "new":
        new(args.file)
    else:
        report = check(args.file)
        print(json.dumps(report))
        if not report["meets_threshold"]:
            raise SystemExit(1)
