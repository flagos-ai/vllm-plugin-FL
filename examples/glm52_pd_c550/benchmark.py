# SPDX-License-Identifier: Apache-2.0
"""One fresh warm-up and three measured rounds per length via the PD router."""

import argparse
import json
import math
import os
import shlex
import statistics
import subprocess
from pathlib import Path

from launch import LOG, WEIGHTS, deployment, runtime_env

METRICS = (
    "total_token_throughput",
    "mean_ttft_ms",
    "p99_ttft_ms",
    "mean_tpot_ms",
    "output_throughput",
)
LABELS = (
    "total tok/s",
    "Mean TTFT (ms)",
    "P99 TTFT (ms)",
    "Mean TPOT (ms)",
    "output toks/s",
)
LENGTHS = {"short": (1024, 4096), "mid": (16384,), "long": (65536,)}
# H100 total and output references. Compare with unrounded thresholds.
REFERENCE = {
    1024: (2530.95, 1265.48),
    4096: (6429.84, 1285.97),
    16384: (9264.15, 544.95),
    65536: (14216.44, 218.71),
}


def command(length, run, directory):
    return [
        "/opt/conda/bin/vllm",
        "bench",
        "serve",
        "--backend",
        "vllm",
        "--model",
        "glm52",
        "--tokenizer",
        WEIGHTS,
        "--endpoint",
        "/v1/completions",
        "--host",
        "localhost",
        "--port",
        "9840",
        "--dataset-name",
        "random",
        "--ignore-eos",
        "--random-input-len",
        str(length),
        "--random-output-len",
        "1024",
        "--max-concurrency",
        "64",
        "--num-prompts",
        "64",
        "--save-result",
        "--result-dir",
        str(directory),
        "--result-filename",
        f"bench-{length}-{run}.json",
    ]


def validate(data, length):
    counts = [
        data[k]
        for k in ("completed", "failed", "total_input_tokens", "total_output_tokens")
    ]
    if counts != [64, 0, 64 * length, 65536]:
        raise ValueError(f"Incomplete benchmark: {counts}")
    row = [float(data[k]) for k in METRICS]
    duration = float(data["duration"])
    if not all(math.isfinite(v) and v > 0 for v in [duration, *row]):
        raise ValueError("Invalid duration or metrics")
    for observed, tokens in ((row[0], sum(counts[2:])), (row[-1], counts[-1])):
        if not math.isclose(observed, tokens / duration, rel_tol=1e-6):
            raise ValueError(
                "Token count and duration do not reproduce the reported throughput"
            )
    return row


def summarize(rows, length):
    if len(rows) != 3:
        raise ValueError("Three measured rounds are required")
    median = [statistics.median(col) for col in zip(*rows)]
    gates = [x / 3.4 * 0.8 for x in REFERENCE[length]]

    def passed(row):
        return row[0] >= gates[0] and row[-1] >= gates[1]

    return {
        "input_tokens": length,
        "metrics": LABELS,
        "rounds": rows,
        "median": median,
        "minimum_total": gates[0],
        "minimum_output": gates[1],
        "round_pass": [passed(row) for row in rows],
        "pass": passed(median),
    }


def run_length(length, directory, env):
    rows = []
    for i in range(4):
        cmd = command(length, i, directory)
        result = directory / cmd[-1]
        if result.exists():
            raise FileExistsError(result)
        print("warmup" if i == 0 else f"round {i}", shlex.join(cmd), flush=True)
        with result.with_suffix(".log").open("x") as log:
            subprocess.run(
                cmd,
                check=True,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=5400,
            )
        row = validate(json.loads(result.read_bytes()), length)
        print(" ".join(f"{v:.2f}" for v in row), flush=True)
        if i:
            rows.append(row)
    report = summarize(rows, length)
    with (directory / f"{length}-median.json").open("x") as out:
        json.dump(report, out, indent=2)
    print(" | ".join(LABELS))
    print(" | ".join(f"{v:.2f}" for v in report["median"]), flush=True)
    return report["pass"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+")
    args = parser.parse_args()
    role, profile, hosts = deployment()
    lengths = args.lengths or LENGTHS[profile]
    if (
        role != "p0"
        or len(lengths) != len(set(lengths))
        or not set(lengths) <= set(LENGTHS[profile])
    ):
        parser.error("Use P0, unique lengths and the installed profile")
    env = runtime_env(os.environ, role, profile, hosts)
    success = [run_length(n, Path(LOG), env) for n in lengths]
    if not all(success):
        raise SystemExit("Throughput below reference gate")


if __name__ == "__main__":
    main()
