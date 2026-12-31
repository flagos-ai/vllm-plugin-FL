# SPDX-License-Identifier: Apache-2.0
"""Offline CPU tests for the released routing implementation. No model traffic."""

import asyncio
import contextlib
import hashlib
import json
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions are required")
where = Path(__file__).resolve().parent / "pd"
sig = hashlib.sha256((where / "pipeline_cohort.py").read_bytes()).hexdigest()
sys.path.insert(0, str(where))

from pipeline_cohort import Capacity, HTTPException, PipelineAdmission, TokenEvidence


async def blocked(c, amount):
    task = asyncio.create_task(c.acquire(amount))
    await asyncio.sleep(0)
    assert not task.done() and len(c.queue) == 1
    return task


async def check(pp, n, limit, p, d, slots, expected):
    api = "/v1/completions"
    a = PipelineAdmission("lookahead", p, d, slots)
    a.max_model_len = 67584
    cost = await a.estimate(
        api, dict(prompt=[1] * n, max_completion_tokens=limit), None
    )
    pc, dc, m = expected
    assert cost == (pc, dc)
    for _ in range(m):
        await asyncio.wait_for(a.d.acquire(dc), 1)
    assert a.d.used == m * dc and a.d.active == m
    extra = await blocked(a.d, dc)
    await a.d.release(dc)
    await asyncio.wait_for(extra, 1)
    assert a.d.used == m * dc and a.d.active == m
    for _ in range(m):
        await a.d.release(dc)
    assert a.d.used == a.d.active == len(a.d.queue) == 0
    return dict(
        profile=pp,
        input=n,
        maximum=limit,
        P=pc,
        D=dc,
        router_admitted=m,
        remaining=d - dc * m,
        waited=True,
        resumed_after_release=True,
        final_used=a.d.used,
    )


async def expect(f, status):
    try:
        await f
    except HTTPException as ex:
        assert ex.status_code == status
    else:
        raise AssertionError("unexpected success")


async def run():
    fixtures = [
        ("short", 1024, 1024, 79040, 163840, 32, (1088, 2048, 32)),
        ("short", 4096, 1024, 79040, 163840, 32, (4160, 5120, 32)),
        ("mid", 16384, 1024, 79040, 174080, 32, (16448, 17408, 10)),
        ("long", 65536, 1024, 131200, 199680, 3, (65600, 66560, 3)),
        ("mid", 1, 64000, 79040, 174080, 32, (64, 64064, 2)),
        ("mid", 3584, 64000, 79040, 174080, 32, (3648, 67584, 2)),
    ]
    ok = [await check(*f) for f in fixtures]
    a = PipelineAdmission("lookahead", 79040, 174080, 32)
    a.max_model_len = 67584
    bad = [
        dict(prompt=[1] * 3585, max_tokens=64000),
        dict(prompt=[1], max_tokens=-1),
        dict(prompt=[1], n=2),
        dict(prompt=[1], kv_transfer_params={}),
    ]
    for req in bad:
        await expect(a.estimate("/v1/completions", req, None), 422)
    await expect(a.d.acquire(174081), 422)
    c = Capacity(100, 1)
    await c.acquire(75)
    wait = await blocked(c, 26)
    wait.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await wait
    assert not c.queue and (c.used, c.active) == (75, 1)
    wait = await blocked(c, 25)
    await c.fail()
    await expect(wait, 503)
    await c.release(75)
    assert not c.queue and c.used == c.active == 0
    ev = TokenEvidence()
    assert not ev.feed(b'data: {"choices":[{"delta":{"role":"assistant"}}]}\r\n\r\n')
    assert not ev.feed(b'data: {"choices":[{"del')
    assert ev.feed(b'ta":{"content":"a"}}]}\n\n')
    return dict(
        source_sha256=sig,
        limits=ok,
        rejected_422=len(bad) + 1,
        cancelled_waiter_removed=True,
        failed_admission=503,
        role_only_is_evidence=False,
        fragmented_event_recognized=True,
    )


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), sort_keys=True))
