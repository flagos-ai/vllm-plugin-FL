# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Generate paired C550 evidence and validate a separate human review."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from attribution import collect
from capture import OPERATORS, file_sha, source_receipt

HEADER = ("id", "function", "pair_sha256", "decision", "evidence")
TRACE = "rank0.cv3.pt.trace.json"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def check_run(root, side):
    profile = root / "profile"
    meta = read(profile / "receipt.json")
    trace = profile / TRACE
    require(meta["side"] == side and meta["rank"] == 0, "Wrong trace side or rank")
    require(file_sha(trace) == meta["sha256"], "Trace digest mismatch")
    require(meta["source"] == source_receipt(), "Review using the same source revision")
    require(
        meta["requests"] == meta["warmup"] == meta["concurrency"] == 16
        and meta["seed"] == 20261110
        and meta["flow_steps"] == 5,
        "Wrong capture settings",
    )
    require(
        meta["manifest"]
        == "7cd29f701743e6c7033edbca764ddc0b979de8c4f4907eff5e5454682114661f",
        "Wrong Seed-TTS manifest",
    )
    if side == "native":
        require(
            meta["worker"] == "vllm.v1.worker.gpu_worker.Worker"
            and not meta["registrations"]
            and meta["versions"]["vllm"] == "0.28.0",
            "Unexpected vendor worker",
        )
        loads = []
    else:
        require(
            "vllm_fl" in meta["worker"] and meta["versions"]["vllm"] == "0.28.0+empty",
            "Expected the FL worker",
        )
        load_file = profile / "loads.jsonl"
        require(meta["loads_sha256"] == file_sha(load_file), "JIT receipt mismatch")
        loads = [json.loads(line) for line in load_file.read_bytes().splitlines()]
        require(
            loads and meta["registrations"], "Missing provider or registration evidence"
        )
        for tag, reg in meta["registrations"].items():
            require(
                tag
                == f"cv3.dispatch.aten::{reg['schema']}#{reg['source_sha256'][:16]}",
                "Registration digest mismatch",
            )
            if reg["module"].startswith("vllm_fl.models.cosyvoice3."):
                key = reg["module"].replace(".", "/") + ".py"
                require(
                    meta["source"].get(key) == reg["source_sha256"],
                    "Unverified R11 dispatch",
                )
    passes = [read(root / f"{name}.json") for name in ("warmup", "measured")]
    for phase, row in zip(("warmup", "measured"), passes, strict=True):
        require(
            row["phase"] == phase
            and row["profile"] == side
            and row["status"] == "completed"
            and row["capture_only"]
            and row["seedtts_en_verified"]
            and not row["low_std"]
            and row["completed"] == row["max_api_overlap"] == row["concurrency"] == 16
            and len(set(row["ids"])) == len(row["ids"]) == 16
            and not any(row["cleanup"].values()),
            f"Incomplete {side} {phase}",
        )
    require(passes[0]["ids"] == passes[1]["ids"], "Changed order between passes")
    return meta, passes[1]["ids"], trace, loads


def build(pair):
    runs = [check_run(pair / side, side) for side in ("native", "r11")]
    (left, ids, _, _), (right, other, _, _) = runs
    require(left["sha256"] != right["sha256"], "Reused trace")
    require(
        ids == other
        and left["checkpoint"] == right["checkpoint"]
        and left["graph"] == right["graph"],
        "Incompatible model, graph or inputs",
    )
    for pkg in ("torch", "torchaudio", "transformers"):
        require(left["versions"][pkg] == right["versions"][pkg], f"{pkg} mismatch")
    unmatched = {"native": {}, "r11": {}}
    sides = [
        collect(path, meta, loads, unmatched=unmatched[meta["side"]])
        for meta, _, path, loads in runs
    ]
    require(all(sides), "No reference or candidate mappings")
    evidence = {
        "unmatched": unmatched,
        "receipts": {
            m["side"]: file_sha(path.parent / "receipt.json") for m, _, path, _ in runs
        },
        "functions": [
            dict(id=i, function=fn, native=sides[0].get(i, []), r11=sides[1].get(i, []))
            for i, fn in enumerate(OPERATORS, 1)
        ],
    }
    return (
        json.dumps(evidence, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    )


def validate_hit(item, items):
    # Graph lengths vary across traces. Normalize each side by its own number of slots.
    ratio = {13: 48, 17: 24, 20: 23, 43: 1, 47: 1}.get(item["id"])
    slots = next(row for row in items if row["id"] == 40)
    steps = {side: sum(x["calls"] for x in slots[side]) for side in ("native", "r11")}
    for side in ("native", "r11"):
        if ratio:
            require(
                steps[side]
                and sum(x["calls"] for x in item[side]) == steps[side] * ratio,
                f"Inconsistent graph role for ID {item['id']}",
            )
    # The capture covers 16 full utterances, five Flow steps, 22 DiT blocks.
    fused = {
        11: ("cv3_dit_adaptive_layer_norm", 16 * 5 * 45),
        14: ("cv3_flow_rotary_qk", 16 * 5 * 22),
        18: ("cv3_flow_rotary_qk", 16 * 5 * 22),
        23: ("cv3_flow_rotary_qk", 16 * 5 * 22),
        25: ("cv3_hift_snake", 16 * 72),
        35: ("cv3_hift_snake", 16 * 72),
    }
    if item["id"] in fused:
        name, expected = fused[item["id"]]
        require(
            sum(r["calls"] for r in item["r11"] if r["kernel"] == name) == expected,
            f"Incomplete fused branch: {name}",
        )
    if item["id"] in (15, 22, 29, 42, 45, 46):
        require(
            steps["r11"] > 0
            and sum(
                x["calls"] for x in item["r11"] if x["kernel"] == "cv3_topk_threshold"
            )
            == steps["r11"],
            "Missing top-k trials",
        )
    if item["id"] in (37, 45):
        require(
            any(x["kernel"] == "embedding_kernel" for x in item["r11"]),
            "No embedding lookup evidence",
        )
    require(
        item["native"] and item["r11"], f"Missing paired launches for ID {item['id']}"
    )
    require(
        all(row["load_lines"] for row in item["r11"]),
        f"Mixed, native or unverified provider for ID {item['id']}",
    )
    # A shared index update alone cannot distinguish the sampler's writes.
    require(
        item["id"] != 39,
        "No independent sampling-write marker: leave ID 39 unconfirmed",
    )


def check(items, digest, path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(tuple(reader.fieldnames or ()) == HEADER, "Unexpected review columns")
        rows = list(reader)
    require(len(items) == len(rows) == len(OPERATORS), "Incomplete operator review")
    hits = []
    for index, (item, row) in enumerate(zip(items, rows, strict=True), 1):
        require(
            row["id"] == str(index)
            and row["function"] == OPERATORS[index - 1]
            and row["pair_sha256"] == digest
            and None not in row,
            "Wrong review ID or evidence",
        )
        require(
            row["decision"] in ("hit", "miss", "mixed", "unknown")
            and (row["evidence"] or "").strip(),
            f"Record the manual decision and evidence for ID {index}",
        )
        if row["decision"] == "hit":
            validate_hit(item, items)
            hits.append(index)
    n = len(items)
    return dict(
        confirmed=len(hits),
        reviewed_hits=hits,
        total=n,
        coverage=len(hits) / n,
        passed=len(hits) * 5 >= n * 4,
        pair_sha256=digest,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "check"))
    parser.add_argument("pair", type=Path)
    options = parser.parse_args()
    folder = options.pair
    evidence = build(folder)
    digest = hashlib.sha256(evidence).hexdigest()
    items = json.loads(evidence)["functions"]
    path = folder / "evidence.json"
    if options.mode == "prepare":
        with path.open("xb") as f:
            f.write(evidence)
        with (folder / "review.csv").open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(HEADER)
            writer.writerows(
                [i, name, digest, "pending", ""] for i, name in enumerate(OPERATORS, 1)
            )
        print("Paired evidence saved. Human review required before scoring.")
        return
    require(path.read_bytes() == evidence, "Paired evidence changed")
    report = check(items, digest, folder / "decisions.csv")
    print(json.dumps(report))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
