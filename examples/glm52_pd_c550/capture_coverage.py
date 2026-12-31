# SPDX-License-Identifier: Apache-2.0
"""Collect one 4K GLM-5.2 PD window on a dedicated short deployment."""

import argparse
import asyncio
import hashlib
import json
import math
import random
import re
import shlex
import signal
import time
import uuid
from pathlib import Path

import launch
import readiness

REQUESTS = 64
INPUT = 4096
OUTPUT = 1024
# Continue the readiness seed range after its two probes. The measured inputs
# retain the original 4K sequence and the default json.dumps byte encoding.
INPUTS = {
    "warmup": (
        20271223,
        "cbd4677d629bd6705cd8bf3cec6172597265386ce20085cdabb28dede69405ac",
    ),
    "capture": (
        20261221,
        "5da29846e4eb0fb316e41edf73c9a30a358dc50142e5075ee92a35a8ec7626a9",
    ),
}
COUNTERS = (
    "prompt_tokens_total",
    "generation_tokens_total",
    "external_prefix_cache_hits_total",
    "num_preemptions_total",
    "num_requests_running",
    "num_requests_waiting",
)
SOURCES = ("external_kv_transfer", "local_compute", "local_cache_hit")


def require(value, message):
    if not value:
        raise RuntimeError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def inputs(phase):
    seed, expected = INPUTS[phase]
    rows = []
    for i in range(REQUESTS):
        rng = random.Random(seed + i)
        rows.append([rng.randrange(1024, 30000) for _ in range(INPUT)])
    require(digest(rows) == expected, f"{phase}: unexpected input digest")
    return rows


def write(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
        f.write("\n")


def event(out, action, **values):
    record = {"time": time.time(), "action": action, **values}
    with (out / "events.jsonl").open("a", encoding="utf-8") as f:
        print(json.dumps(record), file=f)
    print(json.dumps(record), flush=True)


def parse_metrics(text, side):
    """Require one engine, the short KV budget, and all source counters."""
    values = {}
    cache = None
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        match = re.fullmatch(r"vllm:(\w+)\{(.*)\}\s+(\S+)", line)
        if not match:
            continue
        name, labels, raw = match.groups()
        if name not in (
            *COUNTERS,
            "request_success_total",
            "prompt_tokens_by_source_total",
            "cache_config_info",
        ):
            continue
        attrs = dict(re.findall(r'(\w+)="([^"]*)"', labels))
        require(attrs.get("engine") == "0", f"{side}: unexpected engine")
        number = float(raw)
        require(
            math.isfinite(number) and number.is_integer() and number >= 0,
            f"Invalid {name}",
        )
        if name == "cache_config_info":
            require(
                cache is None and number == 1, f"{side}: ambiguous KV configuration"
            )
            cache = attrs
            continue
        require(attrs.get("model_name") == "glm52", f"{side}: unexpected model")
        if name == "request_success_total":
            name = "finished_" + attrs["finished_reason"]
        elif name == "prompt_tokens_by_source_total":
            name = attrs["source"]
        require(name not in values, f"{side}: duplicate counter {name}")
        values[name] = int(number)
    require(
        cache
        and cache.get("kv_cache_memory_bytes") == str(launch.CONFIG["short"][side][0])
        and cache.get("enable_prefix_caching") == "False"
        and cache.get("gpu_memory_utilization") == "0.93"
        and cache.get("block_size") == "64",
        f"{side}: expected the short engine without prefix caching",
    )
    missing = (
        set(
            (
                *COUNTERS,
                *SOURCES,
                "finished_length",
                "finished_error",
                "finished_abort",
                "finished_stop",
            )
        )
        - values.keys()
    )
    require(not missing, f"{side}: missing counters {sorted(missing)}")
    return values


def verify_counts(side, values, n, generated):
    """Check the probe baseline or a single configured round, never a blended result."""
    total = n * INPUT
    expected = {
        "finished_length": n,
        "prompt_tokens_total": total,
        "generation_tokens_total": n if side == "p" else generated,
        "local_cache_hit": 0,
        "num_preemptions_total": 0,
        "num_requests_running": 0,
        "num_requests_waiting": 0,
    }
    for key, value in values.items():
        if key in expected:
            require(
                value == expected[key],
                f"{side}: {key}={value}, expected {expected[key]}",
            )
        elif key.startswith("finished_"):
            require(value == 0, f"{side}: unexpected finish {key}={value}")
    external, local, cached = (
        values[k]
        for k in (
            "external_kv_transfer",
            "local_compute",
            "external_prefix_cache_hits_total",
        )
    )
    if side == "p":
        require(
            (local, external, cached) == (total, 0, 0),
            "Unexpected prefill token sources",
        )
    else:
        require(
            external + local == total
            and 0 <= local <= n
            and total - n <= cached <= total,
            "Unexpected decode KV transfer or local computation",
        )


def delta(side, before, after):
    require(before.keys() == after.keys(), f"{side}: counter set changed")
    diff = {key: value - before[key] for key, value in after.items()}
    require(min(diff.values()) >= 0, f"{side}: counter reset")
    verify_counts(side, diff, REQUESTS, REQUESTS * OUTPUT)
    return diff


async def controls(session, servers, command):
    """Do not retry profile transitions, even when no acknowledgement arrives."""

    async def one(base):
        async with session.post(
            base + "/" + command, allow_redirects=False
        ) as response:
            await response.read()
            return response.status

    results = await asyncio.gather(
        *(one(url) for url in servers.values()), return_exceptions=True
    )
    return {
        key: (type(result).__name__ if isinstance(result, BaseException) else result)
        for key, result in zip(servers, results)
    }


async def sample(session, servers, out, phase, label):
    counters = {}
    for side, url in servers.items():
        async with session.get(
            url + "/metrics", allow_redirects=False, timeout=30
        ) as res:
            require(res.status == 200, f"{side}: metrics HTTP {res.status}")
            text = await res.text()
        with (out / f"{phase}-{side}-{label}.metrics").open("x", encoding="utf-8") as f:
            f.write(text)
        counters[side] = parse_metrics(text, side)
    return counters


async def request(session, router, index, prompt, client_id):
    body = {
        "model": "glm52",
        "prompt": prompt,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": OUTPUT,
        "temperature": 0,
        "ignore_eos": True,
        "add_special_tokens": False,
    }
    started = time.monotonic()
    first = usage = finish = response_id = None
    done = False
    async with session.post(
        router + "/v1/completions",
        json=body,
        headers={"X-Request-Id": client_id},
        allow_redirects=False,
    ) as res:
        require(res.status == 200, f"Request {index}: HTTP {res.status}")
        async for line in res.content:
            if not line.startswith(b"data:"):
                continue
            value = line[5:].strip()
            if value == b"[DONE]":
                done = True
                break
            obj = json.loads(value)
            require(not obj.get("error"), f"Request {index}: stream error")
            # The router assigns a new UUID to each P+D transaction.
            if obj.get("id"):
                response_id = response_id or obj["id"]
                require(
                    obj["id"] == response_id, f"Request {index}: response ID changed"
                )
            for choice in obj.get("choices", []):
                if first is None:
                    first = time.monotonic()
                if choice.get("finish_reason") is not None:
                    finish = choice["finish_reason"]
            if obj.get("usage"):
                usage = obj["usage"]
    require(
        done
        and response_id
        and first is not None
        and finish == "length"
        and usage
        and usage.get("prompt_tokens") == INPUT
        and usage.get("completion_tokens") == OUTPUT,
        f"Request {index}: invalid stream terminator, usage, ID or finish reason",
    )
    return dict(
        index=index,
        client_id=client_id,
        response_id=response_id,
        prompt_sha256=digest(prompt),
        prompt_tokens=INPUT,
        completion_tokens=OUTPUT,
        finish_reason=finish,
        done=done,
        first_s=first - started,
        elapsed_s=time.monotonic() - started,
    )


async def batch(session, router, rows, out, phase):
    async def one(i, row):
        client_id = uuid.uuid4().hex
        try:
            record = await request(session, router, i, row, client_id)
        except Exception as exc:
            record = dict(
                index=i,
                client_id=client_id,
                error=type(exc).__name__,
                message=str(exc)[:180],
            )
        with (out / f"{phase}.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(record), file=f)
        return record

    # All calls are submitted once. Drain them before closing a profiler even if
    # a peer fails. A partial batch must never become a second admission wave.
    jobs = asyncio.gather(
        *(one(i, row) for i, row in enumerate(rows)), return_exceptions=True
    )
    try:
        items = await asyncio.shield(jobs)
    except asyncio.CancelledError:
        await jobs
        raise
    failed = [
        i for i, x in enumerate(items) if isinstance(x, BaseException) or "error" in x
    ]
    require(not failed, f"{phase}: failed request indices {failed}")
    return items


def validate_receipts(rows, items):
    require(len(items) == len(rows) == REQUESTS, "Incomplete response set")
    require(
        {x["index"] for x in items} == set(range(REQUESTS)), "Invalid request indices"
    )
    for key in ("client_id", "response_id"):
        require(
            len({x[key] for x in items if x.get(key)}) == REQUESTS,
            f"Duplicate or missing {key}",
        )
    for item in items:
        require(
            item["prompt_sha256"] == digest(rows[item["index"]])
            and item["prompt_tokens"] == INPUT
            and item["completion_tokens"] == OUTPUT
            and item["done"] is True
            and item["finish_reason"] == "length"
            and 0 <= item["first_s"] <= item["elapsed_s"],
            "Invalid per-request receipt",
        )


async def run_phase(session, router, servers, out, phase, rows, previous, interrupted):
    before = await sample(session, servers, out, phase, "before")
    if previous is None:
        for side, values in before.items():
            verify_counts(side, values, 2, 16)
    else:
        require(
            before == previous, "Traffic or counter reset between warm-up and capture"
        )
    require(not interrupted.is_set(), "Interrupted before phase")
    event(out, phase, stage="begin", sha256=INPUTS[phase][1])
    profile = phase == "capture"
    try:
        if profile:
            # Both start calls may have reached their servers even on a lost reply.
            active = await controls(session, servers, "start_profile")
            event(out, "start_profile", results=active)
            require(active == {"p": 200, "d": 200}, f"Profile start failure: {active}")
        require(not interrupted.is_set(), "Interrupted before sending batch")
        items = await batch(session, router, rows, out, phase)
        validate_receipts(rows, items)
    finally:
        if profile:
            stopped = await controls(session, servers, "stop_profile")
            event(out, "stop_profile", results=stopped)
        after = await sample(session, servers, out, phase, "after")
    if profile:
        require(stopped == {"p": 200, "d": 200}, f"Profile stop failure: {stopped}")
    counters = {key: delta(key, before[key], after[key]) for key in servers}
    event(out, phase, stage="end", count=len(items), delta=counters)
    return after


def local_worker_receipts(log):
    for rank in range(8):
        rows = [
            json.loads(x)
            for x in (log / f"worker-{rank}.jsonl").read_text().splitlines()
        ]
        require(
            [r["start"] for r in rows] == [True, False]
            and all(
                r["rank"] == rank
                and r["capture"] is (rank == 0)
                and r["plugins"] == "fl"
                for r in rows
            ),
            f"Unexpected profiling calls on P0 rank {rank}",
        )


def check_start(log, hosts):
    # Check the actual commands. PROFILE alone does not identify the router
    # listening on a reused address. Never attach to a benchmark or QA service.
    for name, cmd in [
        ("p0", launch.worker_args("p0", "short", hosts)),
        ("router", launch.router_args("short", hosts)),
    ]:
        with (log / f"{name}.log").open(encoding="utf-8", errors="replace") as f:
            require(
                shlex.join(cmd) in f.read(32768).splitlines(),
                f"Unexpected {name} launch command",
            )
    require(
        not any(log.glob("worker-*.jsonl")) and not any((log / "profile").iterdir()),
        "Use an unprofiled deployment",
    )
    readiness.verify("p0", "short", 2)


def review(out):
    """Replay the receipt checks without a network connection or GPU."""
    records = [
        json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()
    ]
    expected = [
        ("warmup", "begin"),
        ("warmup", "end"),
        ("capture", "begin"),
        ("start_profile", None),
        ("stop_profile", None),
        ("capture", "end"),
    ]
    require(
        [(r["action"], r.get("stage")) for r in records] == expected,
        "Incomplete or repeated capture",
    )
    for r in records[3:5]:
        require(
            r["results"] == {"p": 200, "d": 200}, "Missing profiler acknowledgement"
        )
    summary = {"profile": "short", "probes": 2, "requests_per_engine": 130}
    previous = None
    seen = set()
    for phase, offset in (("warmup", 0), ("capture", 2)):
        rows = inputs(phase)
        require(
            records[offset]["sha256"] == INPUTS[phase][1], "Unexpected batch digest"
        )
        items = [
            json.loads(x) for x in (out / f"{phase}.jsonl").read_text().splitlines()
        ]
        validate_receipts(rows, items)
        for item in items:
            ids = {item["client_id"], item["response_id"]}
            require(not seen.intersection(ids), "Request ID reused across phases")
            seen.update(ids)
        before, after = [
            {
                s: parse_metrics((out / f"{phase}-{s}-{label}.metrics").read_text(), s)
                for s in ("p", "d")
            }
            for label in ("before", "after")
        ]
        if previous is None:
            for s in before:
                verify_counts(s, before[s], 2, 16)
        else:
            require(before == previous, "Inconsistent warm-up counters")
        previous = after
        counters = {s: delta(s, before[s], after[s]) for s in before}
        end = records[1 if phase == "warmup" else 5]
        require(
            end["delta"] == counters and end["count"] == REQUESTS, "Receipt mismatch"
        )
        summary[phase] = dict(
            requests=REQUESTS,
            input_tokens=INPUT,
            output_tokens=OUTPUT,
            prompt_sha256=INPUTS[phase][1],
            delta=counters,
        )
    paths = ["events.jsonl"]
    for phase in INPUTS:
        paths.append(f"{phase}.jsonl")
        paths.extend(
            f"{phase}-{s}-{label}.metrics"
            for s in ("p", "d")
            for label in ("before", "after")
        )
    summary["sha256"] = {
        name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in paths
    }
    return summary


def verify_receipts(out):
    result = review(out)
    require(
        not (out / "failed.json").exists()
        and result == json.loads((out / "summary.json").read_text()),
        "Incomplete capture or changed summary",
    )
    return result


async def collect(session, hosts, out, interrupted):
    servers = {"p": f"http://{hosts['p0']}:9841", "d": f"http://{hosts['d0']}:9842"}
    router = f"http://{hosts['p0']}:9840"
    for url in (*servers.values(), router):
        async with session.get(
            url + "/health", timeout=10, allow_redirects=False
        ) as res:
            require(res.status == 200, f"Not healthy: {url}")
    previous = None
    # Generate and hash both sets before entering the profiling interval.
    batches = {key: inputs(key) for key in INPUTS}
    for phase, rows in batches.items():
        require(not interrupted.is_set(), "Interrupted before batch")
        previous = await run_phase(
            session, router, servers, out, phase, rows, previous, interrupted
        )
        readiness.verify("p0", "short", 66 if phase == "warmup" else 130)
    require(not interrupted.is_set(), "Interrupted during capture")
    local_worker_receipts(out.parent)
    summary = review(out)
    write(out / "summary.json", summary)
    return summary


async def main_capture():
    role, profile, hosts = launch.deployment()
    require((role, profile) == ("p0", "short"), "Use only a new short deployment on P0")
    log = launch.LOG
    out = log / "coverage"
    # The directory is a one-shot claim, including after a lost connection or error.
    out.mkdir(mode=0o700)
    try:
        check_start(log, hosts)
        import aiohttp

        loop = asyncio.get_running_loop()
        interrupted = asyncio.Event()
        # Do not cancel a successful half of a two-engine transition.
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, interrupted.set)
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=5400),
            trust_env=False,
        ) as session:
            summary = await collect(session, hosts, out, interrupted)
        print(json.dumps(summary), flush=True)
    except BaseException as exc:
        write(
            out / "failed.json",
            {"error": type(exc).__name__, "message": str(exc)[:260]},
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--run",
        action="store_true",
        help="Claim a fresh P0 output directory and send both batches once",
    )
    mode.add_argument(
        "--verify",
        type=Path,
        metavar="DIR",
        help="Recheck a completed receipt directory offline",
    )
    args = parser.parse_args()
    if args.run:
        asyncio.run(main_capture())
    else:
        print(json.dumps(verify_receipts(args.verify)))


if __name__ == "__main__":
    main()
