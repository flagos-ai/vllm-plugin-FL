# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
import time
from collections import deque


def drive(owner, request_id, prompt, params, limit, stops):
    """One owner of LLMEngine.step at a time. All results are delivered by request id."""
    engine = owner.vllm
    channels = owner.vllm_output_queue
    inbox = deque()
    finished = False
    with owner.lock:
        if request_id in channels:
            raise RuntimeError("Duplicate active request id")
        engine.add_request(request_id, prompt, params)
        channels[request_id] = inbox
    try:
        generated = 0
        while True:
            stepped = False
            with owner.lock:
                if not inbox:
                    stepped = True
                    for result in engine.step():
                        token_ids = result.outputs[0].token_ids
                        if not token_ids:
                            if result.finished:
                                raise RuntimeError(
                                    "vLLM finished without any output tokens"
                                )
                            continue
                        # Identical token selection to the original cumulative output loop.
                        channels[result.request_id].append(token_ids[-1])
                concurrent = len(channels) > 1
                pending = list(inbox)
                inbox.clear()
            for token in pending:
                if token in stops:
                    finished = True
                    return
                generated += 1
                if generated == limit:
                    finished = True
                yield token
                if finished:
                    return
            # Only the thread driving this step yields the CPU. No fixed per-token sleep.
            if stepped and (concurrent or not pending):
                time.sleep(0)
    finally:
        with owner.lock:
            channels.pop(request_id, None)
            if not finished:
                engine.abort_request(request_id)
