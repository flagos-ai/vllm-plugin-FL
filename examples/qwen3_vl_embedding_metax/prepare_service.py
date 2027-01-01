# SPDX-License-Identifier: Apache-2.0
"""Explicitly prepare the archive service before timing text embeddings."""

import argparse
import fcntl
import json
import os
import time

import evaluate


def prepare(lengths):
    start = time.monotonic()
    out = evaluate.RESULTS / "startup-preparation"
    with (evaluate.RESULTS / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (evaluate.RESULTS / "bench").exists():
            raise FileExistsError("Prepare before bench in a fresh run directory")
        evaluate.request("health")
        models = json.loads(evaluate.request("v1/models"))["data"]
        if evaluate.MODEL not in [m["id"] for m in models]:
            raise RuntimeError("Expected the archive embedding service")
        out.mkdir()
        summary = []
        for length in lengths:
            # Reuse both checked request sets without activating the profiler.
            for phase, count in (("warmup", 8), ("profiled", 16)):
                bodies = evaluate.payloads(length, phase)
                if len(bodies) != count:
                    raise ValueError("Unexpected preparation input count")
                before = time.monotonic()
                rows = evaluate.replay(length, bodies)
                elapsed = time.monotonic() - before
                if len(rows) != count:
                    raise ValueError("Incomplete preparation receipts")
                receipt = out / f"{length}-{phase}.json"
                receipt.write_bytes(evaluate.encode(rows))
                item = dict(
                    length=length,
                    input_set=phase,
                    requests=count,
                    seconds=elapsed,
                    receipt_sha256=evaluate.digest(receipt),
                    input_sha256=evaluate.REFERENCE["workloads"][str(length)][phase],
                )
                summary.append(item)
                print(json.dumps(item), flush=True)
        report = dict(
            id=evaluate.MODEL,
            completed=sum(item["requests"] for item in summary),
            elapsed_s=time.monotonic() - start,
            profiler_enabled=False,
            preparation=summary,
        )
        (out / "summary.json").write_bytes(evaluate.encode(report))
        print(
            f"Prepared {report['completed']} requests in {report['elapsed_s']:.3f} s "
            f"(separate from bench). See {out}/summary.json",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(prog="evaluate.sh prepare", description=__doc__)
    evaluate.add_lengths(
        parser, "Prepare selected input lengths (default: all). Does not limit bench."
    )
    args = parser.parse_args()
    if os.environ.get("E1_PRESET") != "archive":
        parser.error("Run prepare against the archive service")
    lengths = evaluate.selected_lengths(parser, args.lengths)
    print(
        f"Preparing {lengths} with 24 requests per length at concurrency 8. "
        "No profiling or benchmark scoring.",
        flush=True,
    )
    prepare(lengths)


if __name__ == "__main__":
    main()
