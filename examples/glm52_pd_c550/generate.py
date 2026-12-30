# SPDX-License-Identifier: Apache-2.0
"""Send each approved FlagEval request once, with a maximum of two in flight."""

import json
import os
import random
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from urllib.request import ProxyHandler, Request, build_opener

from score import (
    ENDPOINT,
    EXPECTED_PAYLOADS,
    GEN,
    MODEL,
    ROOT,
    SESSION,
    TASKS,
    answer,
    pin,
    read,
    require,
    signature,
)


def fetch(url, payload=None, timeout=60):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(url, data=body, headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(req, timeout=timeout) as response:
        return json.load(response)


def load_requests():
    requests = {}
    for task, (size, _, _) in TASKS.items():
        loaded = {}
        for doc in range(size):
            job = read(ROOT / "requests" / task / f"doc-{doc:03d}.json")
            requests[task, doc] = job
            loaded[doc] = signature(job)
        require(
            signature(loaded) == EXPECTED_PAYLOADS[task],
            "unexpected FlagEval request set",
        )
    return requests


def prepare():
    producer = f"http://{os.environ['P0_IP']}:9841"
    consumer = f"http://{os.environ['D0_IP']}:9842"
    for url in (producer, consumer):
        (model,) = fetch(url + "/v1/models")["data"]
        require(
            (model["id"], model["max_model_len"]) == (MODEL, 67584), "wrong GLM context"
        )
    requests = load_requests()
    for job in requests.values():
        count = fetch(
            producer + "/tokenize", {"model": MODEL, "messages": job["messages"]}
        )["count"]
        require(0 < count <= 3584, "prompt does not fit a 64000-token completion")
    return requests


def submit(task, doc, job):
    meta = dict(
        task=task,
        doc_id=doc,
        payload_sha256=signature(job),
        generation=GEN,
        session=SESSION,
        endpoint=ENDPOINT,
    )
    label = f"doc-{doc:03d}.json"
    with (ROOT / "sent" / task / label).open("x") as out:
        json.dump(meta, out)
    response = fetch(ENDPOINT, job, 21600)
    receipt = dict(meta, response=response)
    pin(ROOT / "receipts" / task / label, receipt)
    answer(json.dumps(receipt).encode(), task, doc, meta["payload_sha256"])


def main():
    require(bool(SESSION), "missing session")
    require(
        f"http://{os.environ['P0_IP']}:9840/v1/chat/completions" == ENDPOINT,
        "unexpected endpoint",
    )
    requests = prepare()
    pending = {}
    for task, (size, _, _) in TASKS.items():
        for folder in ("receipts", "sent"):
            (ROOT / folder / task).mkdir(parents=True, exist_ok=False)
        order = list(range(size))
        random.Random(1234).shuffle(order)
        pending[task] = deque(order)
    active = {}
    completed = 0
    with ThreadPoolExecutor(2) as pool:
        while active or any(pending.values()):
            while len(active) < 2 and any(pending.values()):
                counts = Counter(active.values())
                task = min(
                    (t for t, q in pending.items() if q), key=lambda t: counts[t]
                )
                doc = pending[task].popleft()
                active[pool.submit(submit, task, doc, requests[task, doc])] = task
            ready, _ = wait(active, return_when=FIRST_COMPLETED)
            for job in ready:
                job.result()
                del active[job]
                completed += 1
                print(f"{completed}/{len(requests)} complete", flush=True)


if __name__ == "__main__":
    main()
