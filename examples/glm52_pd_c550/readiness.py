# SPDX-License-Identifier: Apache-2.0
"""Check both engines, exercise a real handoff, then audit every worker's log."""

import argparse
import asyncio
import json
import random
import re
import time
from collections import Counter
from urllib.request import ProxyHandler, build_opener

from launch import LOG, deployment


def wait(urls, timeout):
    end = time.monotonic() + timeout
    client = build_opener(ProxyHandler({}))
    for url in urls:
        while True:
            try:
                with client.open(url + "/health", timeout=5) as res:
                    if res.status == 200:
                        print("Healthy", url, flush=True)
                        break
            except OSError as exc:
                if time.monotonic() >= end:
                    raise TimeoutError(f"Engine did not start at {url}") from exc
            if time.monotonic() >= end:
                raise TimeoutError(url)
            time.sleep(5)


async def metrics(session, host):
    async with session.get(f"http://{host}:9842/metrics") as response:
        response.raise_for_status()
        text = await response.text()
    rows = [
        line
        for line in text.splitlines()
        if line.startswith("vllm:prompt_tokens_by_source_total{")
    ]
    return tuple(
        sum(float(line.split()[-1]) for line in rows if f'source="{src}"' in line)
        for src in ("external_kv_transfer", "local_compute")
    )


async def request(session, router, i):
    rng = random.Random(20261221 + 10000 + i)
    data = {
        "model": "glm52",
        "prompt": [rng.randrange(1024, 30000) for _ in range(4096)],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 8,
        "temperature": 0,
        "ignore_eos": True,
        "add_special_tokens": False,
    }
    async with session.post(router + "/v1/completions", json=data) as res:
        res.raise_for_status()
        usage = None
        done = False
        async for line in res.content:
            if not line.startswith(b"data:"):
                continue
            value = line[5:].strip()
            if value == b"[DONE]":
                done = True
                break
            obj = json.loads(value)
            if obj.get("error"):
                raise RuntimeError(obj["error"])
            if obj.get("usage"):
                usage = obj["usage"]
        if (
            not done
            or not usage
            or usage["prompt_tokens"] != 4096
            or usage["completion_tokens"] != 8
        ):
            raise RuntimeError(f"Probe {i} failed: {usage}")


async def probe(hosts, router):
    import aiohttp

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=900), trust_env=False
    ) as session:
        before = await metrics(session, hosts["d0"])
        await asyncio.gather(*(request(session, router, i) for i in range(2)))
        after = await metrics(session, hosts["d0"])
    external, local = (b - a for a, b in zip(before, after))
    print(f"Probe completed 2/2, external KV={external}, local compute={local}")
    if external < 8190 or not 0 <= local <= 2:
        raise RuntimeError("Unexpected decode-side token sources")


def require_short_moe(text, ranks):
    # The short W2 path is only entered after the interleaved W13 SwiGLU
    # kernel has executed successfully for the same bucket on that rank.
    seen = {
        (int(rank), int(batch))
        for rank, batch in re.findall(
            r"GLM52 native routed W2 ran rank=(\d+) batch=(\d+)", text
        )
    }
    expected = {(rank, batch) for rank in ranks for batch in (14, 32)}
    if seen != expected:
        raise RuntimeError(
            f"Short decode projection mismatch: missing={sorted(expected - seen)}, "
            f"unexpected={sorted(seen - expected)}"
        )
    print("Verified native W13/W2 on all local short decode ranks at 14 and 32 rows")


def verify(role, profile, requests):
    if (LOG / "kv-error").exists():
        raise RuntimeError("KV mismatch marker present")
    text = (LOG / (role + ".log")).read_text(errors="replace")
    rank0 = int(role[1]) * 8
    ranks = set(range(rank0, rank0 + 8))
    samples = set(
        map(
            int,
            re.findall(
                r"GLM52_SAMPLING_CHECK rank=(\d+) native_exponential=True", text
            ),
        )
    )
    if samples != ranks:
        raise RuntimeError(f"Native sampler not verified on ranks {ranks - samples}")
    event = "SENT" if role.startswith("p") else "OK"
    counts = Counter(map(int, re.findall(rf"GLM52_KV_CHECK {event} rank=(\d+)", text)))
    if counts != Counter(dict.fromkeys(ranks, requests)):
        raise RuntimeError(f"{role}: expected {requests} handoffs/rank, got {counts}")
    if profile == "short":
        if role.startswith("d"):
            require_short_moe(text, ranks)
        matched = set(
            map(int, re.findall(r"GLM52_KV_MATCH (\d+) 6336 379404288", text))
        )
        if matched != ranks:
            raise RuntimeError(f"Serial manifest parity missing on {ranks - matched}")
    minimum = {
        ("short", "d0"): 163840,
        ("mid", "d0"): 174144,
        ("long", "d0"): 199744,
        ("long", "p0"): 131264,
    }.get((profile, role))
    if minimum:
        sizes = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", text)
        if not sizes or int(sizes[-1].replace(",", "")) < minimum:
            raise RuntimeError(f"Check cache capacity on {role}: {sizes}")
    print(
        json.dumps(
            {"role": role, "profile": profile, "kv": counts, "sampler": "native"}
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("wait", "probe", "verify"))
    parser.add_argument(
        "--requests",
        type=int,
        default=2,
        help="Cumulative requests since a clean start",
    )
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    role, profile, hosts = deployment()
    if args.step == "verify":
        verify(role, profile, args.requests)
        return
    if role != "p0":
        parser.error("Run wait and probe from P0")
    if args.step == "wait":
        wait([f"http://{hosts['p0']}:9841", f"http://{hosts['d0']}:9842"], args.timeout)
    else:
        router = f"http://{hosts['p0']}:9840"
        wait([router], min(args.timeout, 120))
        asyncio.run(probe(hosts, router))


if __name__ == "__main__":
    main()
