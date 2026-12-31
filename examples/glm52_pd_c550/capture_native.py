# SPDX-License-Identifier: Apache-2.0
"""Collect an independent, direct Mooncake control for the GLM 4K window."""

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import shlex
import signal
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import capture_coverage as core
import launch
import readiness
from capture_coverage import require

P_BUDGET, D_BUDGET, D_LIMIT = launch.CONFIG["short"]["router"]
P_LIMIT = P_BUDGET // 4160
ENGINE = "glm52-prefill"
PROBE_SHA = "aada08cfd83fef8f5d1ba2ed277a5e08e311202f6e20599333b9522a5dff6a5d"
# The common client submits a logical completion to this local transport.
# Only direct P/D HTTP requests go to the network.
LOCAL = "mooncake:"
ENDPOINT = "/v1/completions"


def check_start(log):
    require(
        (os.environ["ROLE"], os.environ["PROFILE"]) == ("p0", "short"),
        "Run inside a new P0 native short container",
    )
    hosts = launch.addresses(os.environ)
    from native_launch import native_args

    with (log / "p0.log").open(errors="replace") as stream:
        first = stream.readline(32768)
    require(
        shlex.split(first) == native_args("p0", hosts),
        "Unexpected native P0 worker command",
    )
    require(
        not any(log.glob("worker-*.jsonl")) and not any((log / "profile").iterdir()),
        "Use a fresh native deployment",
    )
    require(
        (P_BUDGET, D_BUDGET, D_LIMIT) == (79040, 163840, 32),
        "Incompatible short admission settings",
    )
    return hosts


def check_registry(data):
    require(
        set(data) == {"0"} and data["0"]["engine_id"] == ENGINE,
        "Unexpected Mooncake producer",
    )
    tp = data["0"]["worker_addr"]
    require(set(tp) == {str(i) for i in range(16)}, "Expected TP16")
    for channels in tp.values():
        require(
            set(channels) == {"0"} and channels["0"].startswith("tcp://"),
            "Expected one PP stage per rank",
        )
    require(
        len({channels["0"] for channels in tp.values()}) == 16,
        "Duplicate worker channel",
    )


async def check_health(session, servers, bootstrap, out):
    for url in (*servers.values(), bootstrap):
        query = url == bootstrap
        async with session.get(
            url + ("/query" if query else "/health"), timeout=15, allow_redirects=False
        ) as res:
            require(res.status == 200, "Native endpoint unavailable")
            if query:
                raw = await res.read()
                with (out / "bootstrap.json").open("xb") as stream:
                    stream.write(raw)
                check_registry(json.loads(raw))


async def decode_lines(res, record, release):
    """Release P only when D has produced a token, never on response headers."""
    async for line in res.content:
        if line.startswith(b"data:"):
            payload = line[5:].strip()
            if payload == b"[DONE]":
                record["done"] = True
            else:
                obj = json.loads(payload)
                require(not obj.get("error"), "Decode stream error")
                if obj.get("id"):
                    require(
                        record.setdefault("decode_id", obj["id"]) == obj["id"],
                        "Changed decode ID",
                    )
                for choice in obj.get("choices", []):
                    if (
                        choice.get("text")
                        or choice.get("token_ids")
                        or choice.get("finish_reason")
                    ):
                        release()
                    if choice.get("finish_reason") is not None:
                        record["finish"] = choice["finish_reason"]
                if obj.get("usage"):
                    usage = obj["usage"]
                    record["decode_usage"] = [
                        usage["prompt_tokens"],
                        usage["completion_tokens"],
                    ]
        yield line


class Mooncake:
    """Run the same 4K lookahead admission locally, without a router service."""

    def __init__(self, session, servers, bootstrap, out, interrupted):
        self.http = session
        self.servers = servers
        self.bootstrap = bootstrap
        self.out = out
        self.interrupted = interrupted
        self.p = asyncio.BoundedSemaphore(P_LIMIT)
        self.d = asyncio.BoundedSemaphore(min(D_LIMIT, D_BUDGET // 5120))
        self.phase = "probe"
        self.failed = False

    def get(self, url, **options):
        return self.http.get(url, **options)

    def post(self, url, **options):
        if url == LOCAL + ENDPOINT:
            client = options.get("headers", {}).get("X-Request-Id") or uuid.uuid4().hex
            return self.pair(options["json"], client)
        require(
            url
            in {
                server + "/" + cmd
                for server in self.servers.values()
                for cmd in ("start_profile", "stop_profile")
            },
            "Unexpected control",
        )
        return self.http.post(url, **options)

    @asynccontextmanager
    async def pair(self, body, client):
        require(
            body["max_tokens"] == (8 if self.phase == "probe" else core.OUTPUT)
            and body["stream"]
            and body["stream_options"]["include_usage"]
            and body["model"] == "glm52"
            and len(body["prompt"]) == core.INPUT
            and body["temperature"] == 0
            and body["ignore_eos"]
            and not body["add_special_tokens"],
            "Unexpected native workload",
        )
        transfer = "xfer-" + client
        headers = {"X-Request-Id": client}
        record = dict(
            phase=self.phase,
            client_id=client,
            transfer_id=transfer,
            prompt_sha256=core.digest(body["prompt"]),
        )

        def release():
            if "p_begin" in record and "p_end" not in record:
                record["p_end"] = time.monotonic_ns()
                self.p.release()

        try:
            await self.p.acquire()
            record["p_begin"] = time.monotonic_ns()
            require(
                not self.failed and not self.interrupted.is_set(), "Admission closed"
            )
            producer = dict(
                body,
                stream=False,
                max_tokens=1,
                kv_transfer_params=dict(
                    do_remote_decode=True, do_remote_prefill=False, transfer_id=transfer
                ),
            )
            producer.pop("stream_options")
            async with self.http.post(
                self.servers["p"] + ENDPOINT,
                json=producer,
                headers={**headers, "X-data-parallel-rank": "0"},
                allow_redirects=False,
            ) as res:
                record["p_status"] = res.status
                require(res.status == 200, f"Prefill HTTP {res.status}")
                reply = json.loads(await res.read())
                usage = reply["usage"]
                record["prefill_id"] = reply["id"]
                record["prefill_usage"] = [
                    usage["prompt_tokens"],
                    usage["completion_tokens"],
                ]
                require(
                    record["prefill_usage"] == [4096, 1]
                    and reply["choices"][0]["finish_reason"] == "length",
                    "Unexpected prefill response",
                )
            record["prefilled"] = time.monotonic_ns()
            # The producer retains KV for 480 s. Match the router's 300 s limit.
            await asyncio.wait_for(self.d.acquire(), timeout=300)
            record["d_begin"] = time.monotonic_ns()
            require(not self.failed, "Admission closed")
            consumer = dict(
                body,
                kv_transfer_params=dict(
                    do_remote_decode=False,
                    do_remote_prefill=True,
                    transfer_id=transfer,
                    remote_bootstrap_addr=self.bootstrap,
                    remote_engine_id=ENGINE,
                ),
            )
            async with self.http.post(
                self.servers["d"] + ENDPOINT,
                json=consumer,
                headers=headers,
                allow_redirects=False,
            ) as res:
                record["d_status"] = res.status
                require(res.status == 200, f"Decode HTTP {res.status}")
                yield SimpleNamespace(
                    status=res.status,
                    content=decode_lines(res, record, release),
                    raise_for_status=res.raise_for_status,
                )
                require(
                    record.get("done")
                    and record.get("finish") == "length"
                    and record.get("decode_usage") == [4096, body["max_tokens"]]
                    and record.get("decode_id")
                    and "p_end" in record,
                    "Incomplete native completion",
                )
        except BaseException as exc:
            self.failed = True
            record["error"] = type(exc).__name__
            raise
        finally:
            release()
            if "d_begin" in record:
                record["d_end"] = time.monotonic_ns()
                self.d.release()
            with (self.out / "mooncake.jsonl").open("a", encoding="utf-8") as f:
                print(json.dumps(record), file=f)


def probe_inputs():
    rows = []
    for i in range(2):
        rng = random.Random(20261221 + 10000 + i)
        rows.append([rng.randrange(1024, 30000) for _ in range(4096)])
    require(core.digest(rows) == PROBE_SHA, "Incorrect probe sequence")
    return rows


def peak(rows, side, limit):
    slots = high = 0
    events = [
        (r[side + key], sign)
        for r in rows
        for key, sign in (("_begin", 1), ("_end", -1))
    ]
    for stamp, sign in sorted(events):
        slots += sign
        require(
            type(stamp) is int and 0 <= slots <= limit, "Inconsistent native admission"
        )
        high = max(slots, high)
    return high


def audit(out):
    check_registry(json.loads((out / "bootstrap.json").read_bytes()))
    extra = ["bootstrap.json", "mooncake.jsonl"]
    for side in ("p", "d"):
        for label in ("before", "after"):
            name = f"probe-{side}-{label}.metrics"
            extra.append(name)
            values = core.parse_metrics((out / name).read_text(), side)
            if label == "before":
                core.verify_counts(side, values, 0, 0)
            else:
                core.verify_counts(side, values, 2, 16)
                warm = core.parse_metrics(
                    (out / f"warmup-{side}-before.metrics").read_text(), side
                )
                require(values == warm, "Unexpected traffic after probes")

    rows = [json.loads(x) for x in (out / "mooncake.jsonl").read_text().splitlines()]
    require(
        [r["phase"] for r in rows]
        == ["probe"] * 2 + ["warmup"] * 64 + ["capture"] * 64,
        "Repeated or missing requests",
    )
    for key in ("client_id", "prefill_id", "decode_id"):
        require(
            len({r[key] for r in rows if r.get(key)}) == 130,
            f"Missing or duplicate {key}",
        )
    for r in rows:
        require(
            "error" not in r
            and re.fullmatch("[0-9a-f]{32}", r["client_id"])
            and r["transfer_id"] == "xfer-" + r["client_id"]
            and r["p_status"] == r["d_status"] == 200
            and r["prefill_usage"] == [4096, 1]
            and r["decode_usage"] == [4096, 8 if r["phase"] == "probe" else 1024]
            and r["done"] is True
            and r["finish"] == "length"
            and 0
            < r["p_begin"]
            <= r["prefilled"]
            <= r["d_begin"]
            <= r["p_end"]
            <= r["d_end"],
            "Corrupt native transaction",
        )
    require(
        sorted(r["prompt_sha256"] for r in rows[:2])
        == sorted(map(core.digest, probe_inputs())),
        "Probe mismatch",
    )
    for phase in core.INPUTS:
        matching = {
            r["client_id"]: (r["decode_id"], r["prompt_sha256"])
            for r in rows
            if r["phase"] == phase
        }
        original = [
            json.loads(line)
            for line in (out / f"{phase}.jsonl").read_text().splitlines()
        ]
        require(
            matching
            == {
                r["client_id"]: (r["response_id"], r["prompt_sha256"]) for r in original
            },
            f"{phase}: paired completion mismatch",
        )
    return dict(
        connector="MooncakeConnector",
        probe_sha256=PROBE_SHA,
        transactions=130,
        prefill_tokens=P_BUDGET,
        decode_tokens=D_BUDGET,
        decode_admission=D_LIMIT,
        observed_peaks={
            phase: {
                key: peak([r for r in rows if r["phase"] == phase], key, limit)
                for key, limit in (("p", P_LIMIT), ("d", D_LIMIT))
            }
            for phase in ("probe", *core.INPUTS)
        },
        sha256={k: hashlib.sha256((out / k).read_bytes()).hexdigest() for k in extra},
    )


def verify_native(out):
    summary = core.verify_receipts(out)
    native = audit(out)
    require(
        json.loads((out / "native.json").read_text()) == native,
        "Changed native receipts",
    )
    return dict(summary=summary, native=native)


async def collect(session, hosts, out, interrupted):
    servers = {"p": f"http://{hosts['p0']}:9841", "d": f"http://{hosts['d0']}:9842"}
    bootstrap = f"http://{hosts['p0']}:28998"
    await check_health(session, servers, bootstrap, out)
    transport = Mooncake(session, servers, bootstrap, out, interrupted)
    probe_inputs()
    batches = {key: core.inputs(key) for key in core.INPUTS}
    baseline = await core.sample(session, servers, out, "probe", "before")
    for side in servers:
        core.verify_counts(side, baseline[side], 0, 0)
    responses = await asyncio.gather(
        *(readiness.request(transport, LOCAL, i) for i in range(2)),
        return_exceptions=True,
    )
    after = await core.sample(session, servers, out, "probe", "after")
    require(all(x is None for x in responses), "Native handoff probes failed")
    for side in servers:
        core.verify_counts(side, after[side], 2, 16)
    for phase, rows in batches.items():
        transport.phase = phase
        after = await core.run_phase(
            transport, LOCAL, servers, out, phase, rows, after, interrupted
        )
    require(not interrupted.is_set(), "Interrupted capture")
    native = audit(out)
    summary = core.review(out)
    core.write(out / "native.json", native)
    core.write(out / "summary.json", summary)
    return dict(summary=summary, native=native)


async def run():
    hosts = check_start(launch.LOG)
    out = launch.LOG / "coverage"
    out.mkdir(mode=0o700)
    try:
        import aiohttp

        interrupted = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, interrupted.set)
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=5400), trust_env=False
        ) as session:
            return await collect(session, hosts, out, interrupted)
    except BaseException as exc:
        core.write(
            out / "failed.json", dict(error=type(exc).__name__, message=str(exc)[:240])
        )
        raise


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--run",
        action="store_true",
        help="Claim a fresh native short service and run once",
    )
    mode.add_argument(
        "--verify", type=Path, metavar="DIR", help="Recheck all P/D receipts offline"
    )
    args = cli.parse_args()
    print(
        json.dumps(asyncio.run(run()) if args.run else verify_native(args.verify)),
        flush=True,
    )


if __name__ == "__main__":
    main()
