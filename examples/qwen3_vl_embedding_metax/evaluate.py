# SPDX-License-Identifier: Apache-2.0
"""Run explicit E1 evaluations from the service container, one phase at a time."""

import argparse
import concurrent.futures
import csv
import fcntl
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

MODEL = "Qwen3-VL-Embedding-8B"
BACKEND = "openai-embeddings-chat"
OPTIONS = {
    "add_special_tokens": True,
    "add_generation_prompt": True,
    "truncate_prompt_tokens": None,
    "encoding_format": "float",
}
REFERENCE = json.loads(Path(__file__).with_name("reference.json").read_bytes())
TRACES = Path("/work/traces")
RESULTS = Path("/work/results")
RATES = {1024: 9703.984, 4096: 9250.240, 16384: 7435.264}


def encode(value):
    return json.dumps(
        value, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def request(endpoint, body=None):
    url = f"http://127.0.0.1:{int(os.environ['PORT'])}/{endpoint}"
    req = Request(url, data=body, headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(req, timeout=1800) as res:
        if res.status != 200 or res.url != url:
            raise RuntimeError(f"Unexpected response for {endpoint}")
        return res.read()


def benchmark_command(length, out):
    return [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "bench",
        "serve",
        "--backend",
        BACKEND,
        "--model",
        MODEL,
        "--tokenizer",
        "/model",
        "--endpoint",
        "/v1/embeddings",
        "--host",
        "127.0.0.1",
        "--port",
        os.environ["PORT"],
        "--dataset-name",
        "random",
        "--random-input-len",
        str(length),
        "--random-output-len",
        "1",
        "--random-prefix-len",
        "0",
        "--random-range-ratio",
        "0",
        "--random-batch-size",
        "1",
        "--max-concurrency",
        "8",
        "--num-prompts",
        "1024",
        "--request-rate",
        "inf",
        "--burstiness",
        "1",
        "--seed",
        "0",
        "--num-warmups",
        "0",
        "--ready-check-timeout-sec",
        "0",
        "--percentile-metrics",
        "e2el",
        "--metric-percentiles",
        "50,95,99",
        "--request-id-prefix",
        f"deploydefault-vl_embedding-L{length}-C8-round_1-",
        "--save-result",
        "--save-detailed",
        "--result-dir",
        str(out),
        "--result-filename",
        "result.json",
        "--extra-body",
        json.dumps(OPTIONS),
    ]


def benchmark_metrics(length, result):
    ref = REFERENCE["workloads"][str(length)]
    expected = dict(
        completed=1024,
        num_prompts=1024,
        model_id=MODEL,
        max_concurrency=8,
        tokenizer_id="/model",
        total_input_tokens=ref["total"],
        errors=[""] * 1024,
    )
    if any(result.get(k) != v for k, v in expected.items()) or result.get("failed", 0):
        raise ValueError("Incomplete benchmark or mismatched settings")
    if result.get("backend", result.get("endpoint_type")) != BACKEND:
        raise ValueError("Incorrect embedding backend")
    sizes = result["input_lens"]
    if (
        hashlib.sha256(encode(sizes)).hexdigest() != ref["lengths"]
        or sum(sizes) != ref["total"]
    ):
        raise ValueError("Ordered token counts differ from the native workload")
    elapsed = result["duration"]
    times = sorted(result["latencies"])
    if len(times) != 1024 or not all(
        math.isfinite(x) and x > 0 for x in [*times, elapsed]
    ):
        raise ValueError("Invalid timing data")
    pos = 0.99 * (len(times) - 1)
    i = int(pos)
    rate = sum(sizes) / elapsed
    metrics = dict(
        total_token_throughput=rate,
        mean_e2el_ms=1000 * statistics.fmean(times),
        p99_e2el_ms=1000 * (times[i] + (pos - i) * (times[i + 1] - times[i])),
    )
    if not all(math.isclose(result[k], v, rel_tol=1e-8) for k, v in metrics.items()):
        raise ValueError("Throughput or latency disagrees with raw timings")
    return dict(
        length=length,
        total_input_tokens=sum(sizes),
        duration=elapsed,
        **metrics,
        minimum=RATES[length],
        passed=rate >= RATES[length],
    )


def bench(length, out):
    cmd = benchmark_command(length, out)
    (out / "command.json").write_bytes(encode(cmd))
    with (out / "bench.log").open("x") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, cwd=out)
    return benchmark_metrics(length, json.loads((out / "result.json").read_bytes()))


def payloads(length, phase):
    from vllm.benchmarks.datasets import RandomDataset
    from vllm.tokenizers import get_tokenizer

    warm = phase == "warmup"
    data = RandomDataset(random_seed=int(warm)).sample(
        tokenizer=get_tokenizer(
            "/model", tokenizer_mode="auto", trust_remote_code=False
        ),
        num_requests=8 if warm else 16,
        prefix_len=0,
        input_len=length,
        output_len=1,
        range_ratio=0.0,
        batchsize=1,
    )
    rows = [
        encode(
            dict(
                model=MODEL,
                messages=[
                    dict(role="user", content=[dict(type="text", text=row.prompt)])
                ],
                **OPTIONS,
            )
        )
        for row in data
    ]
    if (
        hashlib.sha256(b"\n".join(rows) + b"\n").hexdigest()
        != REFERENCE["workloads"][str(length)][phase]
    ):
        raise ValueError(
            "Generated profile requests differ from native request SHA-256"
        )
    return rows


def replay(length, bodies):
    barrier = threading.Barrier(8, timeout=60)

    def send(item):
        index, body = item
        if index < 8:
            barrier.wait()
        start = time.monotonic_ns()
        reply = json.loads(request("v1/embeddings", body))
        end = time.monotonic_ns()
        (row,) = reply["data"]
        vector = row["embedding"]
        if (
            row["index"] != 0
            or len(vector) != 4096
            or not all(map(math.isfinite, vector))
            or abs(math.hypot(*vector) - 1) >= 0.015
            or reply["usage"]["prompt_tokens"] != length + 19
        ):
            raise ValueError("Invalid embedding or request length in trace window")
        return dict(
            index=index,
            start=start,
            end=end,
            request=hashlib.sha256(body).hexdigest(),
            vector=hashlib.sha256(encode(vector)).hexdigest(),
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(send, enumerate(bodies)))
    if max(r["start"] for r in rows[:8]) >= min(r["end"] for r in rows[:8]):
        raise ValueError("Expected eight overlapping requests")
    return rows


def capture(length, out):
    def files():
        return {
            p
            for p in TRACES.rglob("*.pt.trace.json*")
            if p.is_file()
            and p.name.endswith((".json", ".json.gz"))
            and not p.name.startswith("graph_capture_")
        }

    warm, measured = (payloads(length, phase) for phase in ("warmup", "profiled"))
    (out / "warmup.json").write_bytes(encode(replay(length, warm)))
    mode = os.environ["E1_PRESET"]
    slots = RESULTS.parent / "slot-mapping"
    details = dict(
        inputs={
            phase: hashlib.sha256(b"\n".join(rows) + b"\n").hexdigest()
            for phase, rows in (("warmup", warm), ("profiled", measured))
        },
        length=length,
        warmup_sha256=digest(out / "warmup.json"),
    )
    if mode == "archive" and slots.is_dir():
        details["nonce"] = uuid.uuid4().hex
        with (slots / "pending.json").open("x") as stream:
            json.dump(details, stream)
    seen = files()
    request("start_profile", b"{}")
    try:
        result = replay(length, measured)
        (out / "requests.json").write_bytes(encode(result))
    finally:
        request("stop_profile", b"{}")
    if "nonce" in details:
        details["slot_sha256"] = digest(slots / f"{length}.json")
    runtime = RESULTS.parent / "runtime-archive.json"
    if mode == "native" or not runtime.exists():
        runtime = RESULTS.parent / "runtime.json"
    (trace,) = files() - seen
    if not trace.stat().st_size:
        raise ValueError("Profiler returned an empty trace")
    return dict(
        **details,
        mode=mode,
        runtime_sha256=digest(runtime),
        requests_sha256=digest(out / "requests.json"),
        trace=str(trace.relative_to(TRACES)),
        sha256=digest(trace),
        requests=len(result),
    )


def review(file, *, slot_verified=False):
    with file.open(newline="") as source:
        parsed = csv.DictReader(source)
        if parsed.fieldnames != ["id", "function", "decision", "evidence"]:
            raise ValueError("Unexpected review columns")
        rows = list(parsed)
    ids = REFERENCE["operators"]
    if len(rows) != len(ids) or {r["id"]: r["function"] for r in rows} != ids:
        raise ValueError("Incomplete or altered review list")
    hits = 0
    for row in rows:
        if (
            row["decision"] not in ("hit", "miss", "mixed", "unknown")
            or None in row
            or not (row["evidence"] or "").strip()
        ):
            raise ValueError("Supply a decision and runtime evidence for each ID")
        if row["id"] == "20" and row["decision"] == "hit" and not slot_verified:
            raise ValueError("Slot hit requires verified handle and device evidence")
        hits += row["decision"] == "hit"
    return dict(
        reviewer_hits=hits,
        total=len(ids),
        coverage=hits / len(ids),
        passed=hits / len(ids) >= 0.8,
    )


def verify_capture(run, mode):
    traces = (run / "traces").resolve(strict=True)
    profile = run / "results/profile"
    checks = json.loads((profile / "summary.json").read_bytes())
    if [c["length"] for c in checks] != list(RATES):
        raise ValueError("Missing trace window")
    requests = []
    for c in checks:
        if c["mode"] != mode or c["requests"] != 16:
            raise ValueError(f"Expected a complete {mode} capture")
        trace = (traces / c["trace"]).resolve(strict=True)
        if not trace.is_relative_to(traces) or digest(trace) != c["sha256"]:
            raise ValueError("Trace has changed since capture")
        for name, count in (("warmup", 8), ("requests", 16)):
            receipt = profile / str(c["length"]) / f"{name}.json"
            if digest(receipt) != c[f"{name}_sha256"]:
                raise ValueError("Request receipts changed since capture")
            rows = json.loads(receipt.read_bytes())
            if [r["index"] for r in rows] != list(range(count)):
                raise ValueError("Incomplete or unordered receipt list")
            requests.extend(r["request"] for r in rows)
    return requests


def add_lengths(parser, help_text):
    parser.add_argument(
        "--lengths",
        action="extend",
        nargs="+",
        type=int,
        choices=list(RATES),
        help=help_text,
    )


def selected_lengths(parser, lengths):
    if lengths is None:
        return list(RATES)
    if len(set(lengths)) != len(lengths):
        parser.error("Select each length once")
    return lengths


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "For coverage, profile native and FL (serve.sh coverage), then run slots. "
            "Review each operator across all "
            "applicable traces in /work/results/profile/review.csv. Record hit, miss, mixed "
            "or unknown plus evidence. Only hits count. retrieval service: run retrieval."
        ),
    )
    parser.add_argument(
        "action", choices=("bench", "profile", "retrieval", "slots", "review")
    )
    add_lengths(
        parser, "Bench only: time 1024 requests per selected length (default: all)."
    )
    parser.add_argument("--run", type=Path, help="FL run directory for offline review")
    parser.add_argument(
        "--native",
        type=Path,
        help="Independent native capture, required for slots and review",
    )
    args = parser.parse_args()
    action = args.action
    out = RESULTS / action
    if action != "bench" and args.lengths is not None:
        parser.error("--lengths applies to bench only")
    lengths = selected_lengths(parser, args.lengths)
    if action not in ("slots", "review") and (args.run or args.native):
        parser.error("--run and --native apply to slots and review only")
    if action in ("slots", "review"):
        if not args.native:
            parser.error("Provide the independent native capture with --native")
        run = args.run or RESULTS.parent
        requests = verify_capture(run, "archive")
        if verify_capture(args.native, "native") != requests:
            raise ValueError("Mismatched native and FL request hashes")
        verified = False
        if action == "slots" or (run / "slot-mapping").exists():
            from slot_evidence import verify_slots

            proof = verify_slots(run, args.native, REFERENCE)
            if action == "slots":
                print(json.dumps(proof))
                return 0
            verified = proof["verified_slot_bindings"]
        report = review(run / "results/profile/review.csv", slot_verified=verified)
        report["verified_native_pair"] = True
        report["verified_slot_bindings"] = verified
        print(json.dumps(report))
        return int(not report["passed"])
    mode = os.environ["E1_PRESET"]
    name = "Qwen/" + MODEL if action == "retrieval" else MODEL
    if (mode == "retrieval") != (action == "retrieval"):
        parser.error("Restart the service with the appropriate preset")
    with (RESULTS / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if name not in [m["id"] for m in json.loads(request("v1/models"))["data"]]:
            raise RuntimeError("Wrong model or service")
        out.mkdir()
        if action == "retrieval":
            from retrieval import evaluate

            summary = evaluate(name, request, out, REFERENCE["datasets"])
        else:
            summary = []
            for length in lengths:
                folder = out / str(length)
                folder.mkdir()
                row = (capture if action == "profile" else bench)(length, folder)
                (folder / "summary.json").write_bytes(encode(row))
                summary.append(row)
                print(json.dumps(row), flush=True)
            if action == "profile" and mode == "archive":
                with (out / "review.csv").open("x", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["id", "function", "decision", "evidence"])
                    for key, fn in REFERENCE["operators"].items():
                        writer.writerow([key, fn, "pending", ""])
        (out / "summary.json").write_bytes(encode(summary))
        return int(any(row.get("passed") is False for row in summary))


if __name__ == "__main__":
    sys.exit(main())
