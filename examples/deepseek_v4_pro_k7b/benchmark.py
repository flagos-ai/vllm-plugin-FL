# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Replay and audit the K7b vLLM random-token throughput protocol.

Use --profile short for 1K/4K, mid for 16K and long for 64K. Each input
length has a 64-request check followed by four independent 256-request
rounds. Only rounds 2 through 4 contribute to the reported mean.
"""

import argparse
import fcntl
import gzip
import json
import math
import os
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

PROFILES = {"short": (1024, 4096), "mid": (16384,), "long": (65536,)}
OUTPUT_LENGTH = 1024
CONCURRENCY = 64
REQUESTS = 256
REPORT = (
    "total_token_throughput",
    "mean_ttft_ms",
    "p99_ttft_ms",
    "mean_tpot_ms",
    "output_throughput",
)
ROUNDS = 4
METRICS = (
    "duration",
    "request_throughput",
    "output_throughput",
    "total_token_throughput",
    *(
        f"{stat}_{kind}_ms"
        for kind in ("ttft", "tpot", "itl", "e2el")
        for stat in ("mean", "median", "p99")
    ),
)


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def build_command(args, length, directory, filename, requests=REQUESTS):
    return [
        "vllm",
        "bench",
        "serve",
        "--backend",
        "vllm",
        "--endpoint",
        "/v1/completions",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--model",
        args.model,
        "--tokenizer",
        args.tokenizer,
        "--dataset-name",
        "random",
        "--random-input-len",
        str(length),
        "--random-output-len",
        str(OUTPUT_LENGTH),
        "--random-range-ratio",
        "0",
        "--random-prefix-len",
        "0",
        "--seed",
        "0",
        "--ignore-eos",
        "--max-concurrency",
        str(CONCURRENCY),
        "--num-prompts",
        str(requests),
        "--request-rate",
        "inf",
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--metric-percentiles",
        "99",
        "--save-result",
        "--save-detailed",
        "--disable-tqdm",
        "--result-dir",
        str(directory),
        "--result-filename",
        filename,
    ]


def read_round(path, args, length, requests=REQUESTS):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        result = json.load(source)
    expected = {
        "model_id": args.model,
        "tokenizer_id": args.tokenizer,
        "num_prompts": requests,
        "max_concurrency": CONCURRENCY,
        "completed": requests,
        "failed": 0,
        "total_output_tokens": requests * OUTPUT_LENGTH,
    }
    for key, value in expected.items():
        if result.get(key) != value:
            raise ValueError(
                f"{path}: expected {key}={value!r}, found {result.get(key)!r}"
            )
    if result.get("output_lens") != [OUTPUT_LENGTH] * requests:
        raise ValueError(
            f"{path}: expected {requests} outputs of {OUTPUT_LENGTH} tokens"
        )
    inputs = result.get("input_lens")
    if (
        not isinstance(inputs, list)
        or len(inputs) != requests
        or any(type(n) is not int or n < 1 for n in inputs)
        or sum(inputs) != result.get("total_input_tokens")
    ):
        raise ValueError(f"{path}: input lengths and total_input_tokens disagree")
    if len(result.get("errors", [])) != requests or any(result["errors"]):
        raise ValueError(f"{path}: vLLM recorded request errors")
    for key in METRICS:
        value = result.get(key)
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{path}: invalid {key}={value!r}")
    if any(result[key] <= 0 for key in METRICS[:4]):
        raise ValueError(f"{path}: expected positive duration and throughput")
    if inputs != [length] * requests:
        raise ValueError(f"{path}: expected exactly {length} prompt tokens")
    times, intervals = result["ttfts"], result["itls"]
    if (
        len(times) != requests
        or len(intervals) != requests
        or any(not t > 0 or not math.isfinite(t) for t in times)
        or any(
            not sample or any(x < 0 or not math.isfinite(x) for x in sample)
            for sample in intervals
        )
    ):
        raise ValueError(f"{path}: incomplete streaming timings")
    ttft = sorted(t * 1000 for t in times)
    p99_index = (requests - 1) * 0.99
    i = int(p99_index)
    recomputed = (
        requests * (length + OUTPUT_LENGTH) / result["duration"],
        statistics.mean(ttft),
        ttft[i] + (p99_index - i) * (ttft[i + 1] - ttft[i]),
        statistics.mean(math.fsum(x) * 1000 / (OUTPUT_LENGTH - 1) for x in intervals),
        requests * OUTPUT_LENGTH / result["duration"],
    )
    for key, value in zip(REPORT, recomputed, strict=True):
        if not math.isclose(result[key], value, rel_tol=1e-6, abs_tol=1e-4):
            raise ValueError(f"{path}: inconsistent {key}")
    return {
        "completed": requests,
        "failed": 0,
        "total_output_tokens": result["total_output_tokens"],
        "total_input_tokens": sum(inputs),
        "target_total_input_tokens": requests * length,
        "observed_input_min": min(inputs),
        "observed_input_max": max(inputs),
        "observed_mean_input_tokens": statistics.mean(inputs),
        "input_length_mismatches": sum(n != length for n in inputs),
        **{key: result[key] for key in METRICS},
    }


def get_round(args, length, number, requests=REQUESTS):
    directory = args.result_dir / f"input-{length}" / f"round-{number}"
    archived = directory / "native.json.gz"
    for raw in (archived, directory / "native.json"):
        if not raw.exists():
            continue
        try:
            row = read_round(raw, args, length, requests)
        except (ValueError, TypeError, gzip.BadGzipFile, EOFError) as error:
            if args.verify_only:
                raise
            print(f"Retrying invalid round: {error}", file=sys.stderr, flush=True)
            raw.rename(directory / f"invalid-{time.time_ns()}-{raw.name}")
        else:
            print(f"Verified {raw}", flush=True)
            return row
    if args.verify_only:
        raise ValueError(f"Missing validated round {archived}")
    directory.mkdir(parents=True, exist_ok=True)
    attempt = f"attempt-{time.time_ns()}"
    pending = directory / f"{attempt}.json"
    log = directory / f"{attempt}.log"
    command = build_command(args, length, directory, pending.name, requests)
    print(f"Running input={length}, round={number}/{ROUNDS}, log={log}", flush=True)
    with log.open("x") as output:
        print(shlex.join(command), file=output, flush=True)
        completed = subprocess.run(
            command,
            stdout=output,
            stderr=subprocess.STDOUT,
            env={**os.environ, "VLLM_PLUGINS": "metax"},
        )
    if completed.returncode:
        raise RuntimeError(f"vllm bench serve exited {completed.returncode}; see {log}")
    row = read_round(pending, args, length, requests)
    # --save-detailed is needed for per-request validation. Compress its exact
    # bytes, including the output text and inter-token timings, after the run.
    compressed = directory / "native.json.gz.tmp"
    with (
        pending.open("rb") as source,
        gzip.open(compressed, "wb", compresslevel=3) as target,
    ):
        shutil.copyfileobj(source, target)
    compressed.replace(archived)
    pending.unlink()
    return row


def benchmark(args):
    # Include the effective vLLM invocation to detect changed workloads on resume.
    manifest = {
        "commands": [
            build_command(args, length, "<round-dir>", "<native.json>")
            for length in PROFILES[args.profile]
        ],
        "round_count": ROUNDS,
        "measured_rounds": [2, 3, 4],
    }
    manifest_path = args.result_dir / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError(
                f"Different benchmark configuration in {manifest_path}; use a new result directory"
            )
    elif args.verify_only or any(args.result_dir.glob("input-*/round-*/native.json*")):
        raise ValueError(f"Cannot verify benchmark provenance without {manifest_path}")
    else:
        write_json(manifest_path, manifest)

    summary = {}
    prescreen = argparse.Namespace(**vars(args))
    prescreen.result_dir = args.result_dir / "check"
    for length in PROFILES[args.profile]:
        get_round(prescreen, length, 1, requests=64)
    for length in PROFILES[args.profile]:
        rounds = [get_round(args, length, n) for n in range(1, ROUNDS + 1)]
        summary[str(length)] = {
            "rounds": [dict(round=n, **row) for n, row in enumerate(rounds, 1)],
            "mean_of_rounds_2_to_4": {
                key: statistics.mean(row[key] for row in rounds[1:]) for key in METRICS
            },
        }
    destination = args.result_dir / "summary.json"
    write_json(destination, summary)
    print(f"Summary: {destination}")
    for name, rows in summary.items():
        print(name, {k: rows["mean_of_rounds_2_to_4"][k] for k in REPORT})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="deepseek-v4-pro-0813-perf")
    parser.add_argument("--tokenizer", default="/model")
    parser.add_argument("--result-dir", type=Path, default=Path("results"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    args.result_dir = args.result_dir.resolve()
    if args.verify_only and not args.result_dir.is_dir():
        parser.exit(1, f"Missing result directory: {args.result_dir}\n")
    args.result_dir.mkdir(parents=True, exist_ok=True)
    try:
        with (args.result_dir / ".bench.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            benchmark(args)
    except BlockingIOError:
        parser.exit(1, f"Another benchmark is using {args.result_dir}\n")
    except (OSError, EOFError, ValueError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Benchmark failed: {error}\n")


if __name__ == "__main__":
    main()
