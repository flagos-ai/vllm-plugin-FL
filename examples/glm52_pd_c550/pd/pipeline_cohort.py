# SPDX-License-Identifier: Apache-2.0
"""Bounded single-P/single-D admission (lookahead or cohort), off by default.

Reserve D's worst-case sequence length, not its current KV occupancy. A P
reservation lives until a real D token proves handoff finished. Client disconnect
drains the already submitted job, so reservations cannot be reused prematurely.
"""

import asyncio
import json
import math
import os
import time
from collections import deque

from fastapi import HTTPException
from fastapi.responses import StreamingResponse


class Capacity:
    def __init__(self, tokens, slots, waves=False):
        self.tokens, self.slots = tokens, slots
        self.used = self.active = 0
        self.queue = deque()
        self.condition = asyncio.Condition()
        self.failed = False
        self.waves = waves
        self.draining = False

    async def acquire(self, amount):
        if amount > self.tokens:
            raise HTTPException(422, "Request exceeds admission KV budget")
        ticket = object()
        async with self.condition:
            self.queue.append(ticket)
            try:

                def admissible():
                    first = self.queue[0] is ticket
                    fits = (
                        self.active < self.slots and self.used + amount <= self.tokens
                    )
                    if self.waves and first and self.active and not fits:
                        self.draining = True
                    return self.failed or (first and fits and not self.draining)

                await self.condition.wait_for(admissible)
                if self.failed:
                    raise HTTPException(503, "Admission paused after backend failure")
                self.used += amount
                self.active += 1
                if self.waves and (
                    self.active == self.slots or self.used == self.tokens
                ):
                    self.draining = True
            finally:
                self.queue.remove(ticket)
                self.condition.notify_all()

    async def release(self, amount):
        async with self.condition:
            self.used -= amount
            self.active -= 1
            assert self.used >= 0 and self.active >= 0
            if self.active == 0:
                self.draining = False
            self.condition.notify_all()

    async def fail(self):
        async with self.condition:
            self.failed = True
            self.condition.notify_all()


class TokenEvidence:
    """Parse SSE boundaries across HTTP chunks; role-only events are not proof."""

    def __init__(self):
        self.buffer = b""

    def feed(self, chunk):
        self.buffer += chunk.replace(b"\r\n", b"\n")
        while b"\n\n" in self.buffer:
            event, self.buffer = self.buffer.split(b"\n\n", 1)
            for line in event.splitlines():
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    continue
                data = json.loads(raw)
                for choice in data.get("choices", []):
                    delta = choice.get("delta") or {}
                    if (
                        choice.get("text")
                        or choice.get("token_ids")
                        or choice.get("finish_reason")
                        or delta.get("content")
                        or delta.get("reasoning_content")
                        or delta.get("reasoning")
                        or delta.get("tool_calls")
                    ):
                        return True
        return False


class ReadyGroups:
    """Bound each producer group by both P and D capacities.

    Seal after a short arrival window even if the group is not full. Joining
    happens only after a P reservation, so waiting for all group members can
    never require more producer KV than was actually reserved.
    """

    def __init__(self, p_tokens, d_tokens, slots, window=0.05):
        if not math.isfinite(window) or not 0 < window <= 1:
            raise ValueError("Cohort arrival window must be in (0, 1] seconds")
        self.p_tokens, self.d_tokens, self.slots = p_tokens, d_tokens, slots
        self.window = window
        self.open = None
        self.groups = {}
        self.next_id = 0

    def seal(self, group):
        if not group["sealed"]:
            group["sealed"] = True
            group["size"] = group["members"]
            group["timer"].cancel()
        if self.open is group:
            self.open = None
        self.release_if_ready(group)

    @staticmethod
    def release_if_ready(group):
        if group["sealed"] and group["ready"] == group["members"]:
            group["event"].set()

    def join(self, p_cost, d_cost):
        if p_cost > self.p_tokens or d_cost > self.d_tokens:
            raise HTTPException(422, "Request exceeds cohort KV budget")
        group = self.open
        if group is not None and (
            group["p"] + p_cost > self.p_tokens
            or group["d"] + d_cost > self.d_tokens
            or group["members"] == self.slots
        ):
            self.seal(group)
            group = None
        if group is None:
            self.next_id += 1
            group = dict(
                id=self.next_id,
                p=0,
                d=0,
                members=0,
                ready=0,
                sealed=False,
                event=asyncio.Event(),
                error=False,
            )
            group["timer"] = asyncio.get_running_loop().call_later(
                self.window, self.seal, group
            )
            self.open = group
            self.groups[group["id"]] = group
        group["members"] += 1
        group["p"] += p_cost
        group["d"] += d_cost
        if (
            group["members"] == self.slots
            or group["p"] == self.p_tokens
            or group["d"] == self.d_tokens
        ):
            self.seal(group)
        return dict(group=group, ready=False, left=False)

    async def ready(self, ticket, timeout=300):
        group = ticket["group"]
        assert not ticket["ready"] and not ticket["left"]
        ticket["ready"] = True
        group["ready"] += 1
        self.release_if_ready(group)
        await asyncio.wait_for(group["event"].wait(), timeout=timeout)
        if group["error"]:
            raise HTTPException(503, "Prefill cohort failed")
        return group["id"], group["size"]

    def leave(self, ticket):
        assert not ticket["left"]
        ticket["left"] = True
        group = ticket["group"]
        group["members"] -= 1
        group["ready"] -= int(ticket["ready"])
        self.release_if_ready(group)
        if not group["members"]:
            group["timer"].cancel()
            self.groups.pop(group["id"])
            if self.open is group:
                self.open = None

    def fail(self):
        for group in self.groups.values():
            group["error"] = True
            group["event"].set()


class EpochGate:
    """Drain a prefetch epoch before admitting potentially long decode jobs.

    FIFO groups can overlap internally. Different groups never overlap, so a
    long decode cannot strand earlier prefetched KV behind the producer TTL.
    """

    def __init__(self):
        self.mode = None
        self.active = 0
        self.queue = deque()
        self.condition = asyncio.Condition()

    async def acquire(self, mode):
        ticket = object()
        async with self.condition:
            self.queue.append(ticket)
            try:
                await self.condition.wait_for(
                    lambda: (
                        self.queue[0] is ticket
                        and (self.active == 0 or self.mode == mode)
                    )
                )
                self.mode = mode
                self.active += 1
            finally:
                self.queue.remove(ticket)
                self.condition.notify_all()

    async def release(self):
        async with self.condition:
            self.active -= 1
            assert self.active >= 0
            self.condition.notify_all()


class PipelineAdmission:
    def __init__(
        self,
        mode,
        prefill_tokens=73728,
        decode_tokens=131072,
        decode_slots=64,
        max_pending=256,
    ):
        if mode not in ("lookahead", "cohort"):
            raise ValueError(mode)
        self.mode = mode
        if min(prefill_tokens, decode_tokens, decode_slots, max_pending) <= 0:
            raise ValueError("Admission limits must be positive")
        # Read from the serving engine once backends are healthy.
        self.max_model_len = None
        # At most one D-sized cohort ahead, including very short prompts that
        # would otherwise fit many waves inside the token budget.
        self.p = Capacity(prefill_tokens, 64)
        self.d = Capacity(decode_tokens, decode_slots, waves=(mode == "cohort"))
        self.cohorts = (
            ReadyGroups(prefill_tokens, decode_tokens, min(64, decode_slots))
            if mode == "cohort"
            else None
        )
        self.max_pending = max_pending
        self.jobs = set()
        self.poisoned = False
        self.epochs = EpochGate()

    async def estimate(self, api, data, client):
        # Existing transparent router remains available for unsupported shapes.
        if data.get("n", 1) != 1 or data.get("best_of", 1) not in (None, 1):
            raise HTTPException(422, "Admission currently supports n=1/best_of=1")
        if any(
            data.get(k) is not None
            for k in (
                "prompt_embeds",
                "suffix",
                "truncate_prompt_tokens",
                "kv_transfer_params",
            )
        ):
            raise HTTPException(422, "Unsupported input transformation for admission")
        maximum = data.get("max_completion_tokens") or data.get("max_tokens")
        if maximum is not None and (type(maximum) is not int or maximum <= 0):
            raise HTTPException(422, "Output limit must be a positive integer")
        prompt = data.get("prompt")
        payload = None
        if api.endswith("/chat/completions"):
            messages = data.get("messages")
            simple = (
                isinstance(messages, list)
                and messages
                and all(
                    isinstance(m, dict) and isinstance(m.get("content"), str)
                    for m in messages
                )
                and not any(
                    data.get(k)
                    for k in (
                        "tools",
                        "tool_choice",
                        "functions",
                        "documents",
                        "response_format",
                        "structured_outputs",
                    )
                )
            )
            if not simple:
                # Complex chat transformations reserve max context conservatively.
                if maximum is not None and maximum > self.max_model_len:
                    raise HTTPException(422, "Output exceeds the model context")
                return ((self.max_model_len + 64) // 64) * 64, (
                    (self.max_model_len + 63) // 64
                ) * 64
            payload = {
                key: data[key]
                for key in (
                    "model",
                    "messages",
                    "add_generation_prompt",
                    "continue_final_message",
                    "add_special_tokens",
                    "chat_template",
                    "chat_template_kwargs",
                )
                if key in data
            }
        elif (
            isinstance(prompt, list) and prompt and all(type(t) is int for t in prompt)
        ):
            count = len(prompt)
            max_len = self.max_model_len
        elif isinstance(prompt, str):
            payload = dict(
                model=data.get("model"),
                prompt=prompt,
                add_special_tokens=data.get("add_special_tokens", True),
            )
        else:
            raise HTTPException(422, "Admission requires one text or token-ID prompt")
        if payload is not None:
            api_key = os.environ.get("OPENAI_API_KEY", "")
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            response = await client["client"].post(
                "/tokenize", json=payload, headers=headers
            )
            if 400 <= response.status_code < 500:
                raise HTTPException(response.status_code, response.text)
            response.raise_for_status()
            parsed = response.json()
            count = parsed["count"]
            max_len = min(parsed["max_model_len"], self.max_model_len)
        total = count + maximum if maximum is not None else max_len
        if count <= 0 or total > max_len:
            raise HTTPException(422, "Prompt and output exceed the model context")
        return ((count + 1 + 63) // 64) * 64, ((total + 63) // 64) * 64

    async def handle(self, api, data, rid, pc, dc, send_prefill, stream_decode):
        if self.poisoned:
            raise HTTPException(503, "Admission paused after backend failure")
        if len(self.jobs) >= self.max_pending:
            raise HTTPException(429, "Admission queue is full")
        p_cost, d_cost = await self.estimate(api, data, pc)
        output_limit = data.get("max_completion_tokens") or data.get("max_tokens")
        epoch_mode = (
            "ahead" if output_limit is not None and output_limit <= 1024 else "serial"
        )
        # Tokenization yields: recheck the bounded job count before insertion.
        if self.poisoned or len(self.jobs) >= self.max_pending:
            raise HTTPException(503 if self.poisoned else 429, "Admission unavailable")
        ready = asyncio.get_running_loop().create_future()
        queue = asyncio.Queue(maxsize=16)
        disconnected = asyncio.Event()

        async def emit(item):
            if disconnected.is_set():
                return
            put = asyncio.create_task(queue.put(item))
            gone = asyncio.create_task(disconnected.wait())
            try:
                await asyncio.wait((put, gone), return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in (put, gone):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(put, gone, return_exceptions=True)

        async def run():
            p_owned = d_owned = submitted = prefilled = epoch_owned = False
            cohort_ticket = None
            clock = time.monotonic
            try:
                await self.epochs.acquire(epoch_mode)
                epoch_owned = True
                if self.poisoned:
                    raise HTTPException(503, "Admission paused after backend failure")
                if epoch_mode == "serial":
                    await self.d.acquire(d_cost)
                    d_owned = True
                await self.p.acquire(p_cost)
                p_owned = True
                if self.cohorts is not None and epoch_mode == "ahead":
                    cohort_ticket = self.cohorts.join(p_cost, d_cost)
                submitted = True
                await send_prefill(pc, api, data, rid)
                prefilled = True
                handoff_deadline = clock() + 300
                if cohort_ticket is not None:
                    await self.cohorts.ready(cohort_ticket)
                if not d_owned:
                    # Producer retention TTL is 480s. Do not pull expired KV.
                    # Cohort and D-capacity waits share the same deadline.
                    await asyncio.wait_for(
                        self.d.acquire(d_cost),
                        timeout=max(0.001, handoff_deadline - clock()),
                    )
                    d_owned = True
                evidence = TokenEvidence()
                async for chunk in stream_decode(pc, dc, api, data, rid):
                    if not ready.done():
                        ready.set_result(None)
                    if p_owned and data.get("stream") and evidence.feed(chunk):
                        await self.p.release(p_cost)
                        p_owned = False
                    await emit(chunk)
                if not ready.done():
                    ready.set_result(None)
            except Exception as exc:
                print(f"PD_ADMISSION request {rid} failed: {exc!r}", flush=True)
                # Unknown in-flight backend state: fail closed instead of
                # admitting more work against potentially orphaned KV.
                rejected_input = (
                    not prefilled
                    and isinstance(exc, HTTPException)
                    and 400 <= exc.status_code < 500
                )
                if submitted and not rejected_input:
                    self.poisoned = True
                    if self.cohorts is not None:
                        self.cohorts.fail()
                    await self.p.fail()
                    await self.d.fail()
                if not ready.done():
                    ready.set_exception(
                        exc
                        if rejected_input
                        else HTTPException(502, "PD backend request failed")
                    )
                await emit(exc)
            finally:
                if cohort_ticket is not None:
                    self.cohorts.leave(cohort_ticket)
                if p_owned:
                    await self.p.release(p_cost)
                if d_owned:
                    await self.d.release(d_cost)
                if epoch_owned:
                    await self.epochs.release()
                await emit(None)

        task = asyncio.create_task(run())
        self.jobs.add(task)
        task.add_done_callback(self.jobs.discard)
        try:
            await ready
        except BaseException:
            disconnected.set()
            raise

        async def generate():
            try:
                while True:
                    chunk = await queue.get()
                    if chunk is None:
                        return
                    if isinstance(chunk, Exception):
                        raise chunk
                    yield chunk
            finally:
                # Keep consuming the backend response to release actual KV.
                disconnected.set()

        media_type = "text/event-stream" if data.get("stream") else "application/json"
        return StreamingResponse(generate(), media_type=media_type)
