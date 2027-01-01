# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Generate, audit or score the 698 authorized FlagEval requests independently.

Run prepare_inputs.sh, then "verify" with --inputs pointing to the prepared folder
containing protocol/ and sample-order.json. "generate" needs a long-profile
service on this host. Run "score" separately for each task in the matching
offline FlagEval image (lm_eval with OpenAI usage and doc_id tracking).
No model outputs, prompts or answers are included here.
"""

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Lock
from urllib.request import ProxyHandler, Request, build_opener

MODEL = "deepseek-v4-pro-0813-perf"
TASKS = {
    "math_500": (
        500,
        "none",
        "94ca1c2c14672f6bc34a3b350c4bb7c78fce833872ae80e7520421b0e8742b36",
    ),
    "gpqa_diamond_generative_cot": (
        198,
        "strict-match",
        "b67301ce369dba3cc865154f87b0cf1ee0a2bf9d655c3052e0681ed7efdfd3b1",
    ),
}
ORDER = "1aca160f84e815e3a337d5e84b5d4852a5f461f2ec8765050974c3cf23cd729d"


def read(file, digest):
    data = file.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected input digest for {file}")
    return json.loads(data)


def signature(obj):
    return sha256(
        json.dumps(
            obj, ensure_ascii=True, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def budget(task, doc, prompt):
    if task == "gpqa_diamond_generative_cot" and doc == 127 and prompt == 2729:
        return 66560 - prompt
    if not 0 < prompt <= 2560:
        raise ValueError("Question exceeds expected input budget")
    return 64000


def load(inputs, task):
    size, _, digest = TASKS[task]
    order = read(inputs / "sample-order.json", ORDER)[task]
    ids = [n for key in ("paired", "sample", "remaining") for n in order[key]]
    if sorted(ids) != list(range(size)) or len(order["paired"]) != 8:
        raise ValueError("Unexpected question order")
    folder = inputs / "protocol"
    # This digest covers the complete ordered map of packet hashes, exact
    # prompt lengths and prompt identities, independent of wrapper metadata.
    index = json.loads((folder / (task + ".json")).read_bytes())
    rows = index["docs"]
    if (
        signature(rows) != digest
        or index["count"] != size
        or index["task"] != task
        or index["samples_sha256"] != ORDER
    ):
        raise ValueError(f"Changed FlagEval protocol for {task}")
    packets = {}
    for doc in ids:
        row = rows[str(doc)]
        packet = read(folder / task / f"doc-{doc:03d}.json", row["file_sha256"])
        if signature(packet) != row["actual_sha256"] or packet["model"] != MODEL:
            raise ValueError(f"Changed request {task}/{doc}")
        expected = budget(task, doc, row["prompt_tokens"])
        if (
            packet["seed"],
            packet["temperature"],
            packet["top_p"],
            packet["top_k"],
            packet["max_completion_tokens"],
        ) != (1234, 0.9, 1.0, -1, expected):
            raise ValueError("Changed sampling conditions")
        packets[doc] = (packet, row)
    return ids, packets


def answer(raw, packet, row):
    usage = raw["usage"]
    limit = packet["max_completion_tokens"]
    (choice,) = raw["choices"]
    end = choice["finish_reason"]
    count = usage["completion_tokens"]
    if (
        usage["prompt_tokens"] != row["prompt_tokens"]
        or usage["total_tokens"] != row["prompt_tokens"] + count
        or not 0 < count <= limit
        or end not in ("length", "stop")
        or (end == "length" and count != limit)
    ):
        raise ValueError("Invalid generation receipt")
    text = choice["message"].get("content") or ""
    if (not text.strip() and end != "length") or text.strip() == "<TIMEOUT>":
        raise ValueError("Missing answer")
    return text, usage


def http(base, route, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    request = Request(
        base + route, data=body, headers={"Content-Type": "application/json"}
    )
    with build_opener(ProxyHandler({})).open(request, timeout=21600) as stream:
        data = stream.read()
    return data.decode() if route == "/metrics" else json.loads(data)


def generate(args, cases):
    base = f"http://127.0.0.1:{args.port}"
    models = http(base, "/v1/models")["data"]
    if not any(m["id"] == MODEL and int(m["max_model_len"]) == 66560 for m in models):
        raise ValueError("Expected the long K7b profile")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    locks = {t: Lock() for t in TASKS}
    for task in TASKS:
        (args.output / task).mkdir()

    def one(task, doc, paired):
        packet, row = cases[task][1][doc]
        if not paired:
            with locks[task]:
                while True:
                    values = re.findall(
                        r"^vllm:kv_cache_usage_perc(?:\{[^\n]+?\})?\s+(\S+)",
                        http(base, "/metrics"),
                        re.M,
                    )
                    if not values:
                        raise RuntimeError("Missing KV telemetry")
                    if max(map(float, values)) < 0.50:
                        break
                    time.sleep(6)
                time.sleep(8)
        tokens = http(
            base, "/tokenize", {"model": MODEL, "messages": packet["messages"]}
        )["count"]
        if tokens != row["prompt_tokens"]:
            raise ValueError(f"Unexpected token count for {task}/{doc}")
        raw = http(base, "/v1/chat/completions", packet)
        with (args.output / task / f"{doc:03d}.json").open("x") as f:
            json.dump({"payload": row["actual_sha256"], "response": raw}, f)
        answer(raw, packet, row)

    def group(task, paired):
        ids = cases[task][0]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for future in [
                pool.submit(one, task, i, paired)
                for i in (ids[:8] if paired else ids[8:])
            ]:
                future.result()

    for paired in (True, False):
        with ThreadPoolExecutor(max_workers=2) as pool:
            for future in [pool.submit(group, t, paired) for t in TASKS]:
                future.result()


def score(args, cases):
    # Run one task in a fresh process. Deny network even if an evaluator
    # attempts a fallback to live requests or to download missing samples.
    def offline(event, _args):
        if event == "socket.connect":
            raise RuntimeError("Offline scoring attempted a network call")

    sys.addaudithook(offline)
    os.environ.update(
        HF_DATASETS_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        OPENAI_API_KEY="EMPTY",
        LMEVAL_DATASET_DOWNLOAD_PATH="/app/lm_eval/tasks",
    )
    from lm_eval.__main__ import cli_evaluate
    from lm_eval.models.openai_completions import OpenAIChatCompletion

    task = args.task
    size, metric, _ = TASKS[task]
    packets = cases[task][1]

    def replay(model, requests, **kwargs):
        if sorted(r.doc_id for r in requests) != list(range(size)):
            raise ValueError("Mismatched FlagEval request IDs")
        out = []
        for r in requests:
            packet, row = packets[r.doc_id]
            prompt, generation = r.args
            messages = model.create_message([prompt])
            if messages != packet["messages"]:
                raise ValueError("Different FlagEval prompt")
            payload = model._create_payload(
                messages, generate=True, gen_kwargs=dict(generation), seed=model._seed
            )
            if signature(payload) != row["requested_sha256"]:
                raise ValueError("Changed FlagEval configuration")
            rec = json.loads((args.output / task / f"{r.doc_id:03d}.json").read_text())
            if rec["payload"] != row["actual_sha256"]:
                raise ValueError("Unexpected request identity")
            out.append(answer(rec["response"], packet, row))
        return out

    destination = args.output / ("scores-" + task)
    destination.mkdir(exist_ok=False)
    OpenAIChatCompletion.generate_until = replay
    sys.argv = [
        "lm_eval",
        "--model",
        "openai-chat-completions",
        "--tasks",
        task,
        "--model_args",
        f"model={MODEL},base_url=http://127.0.0.1:{args.port}/v1/chat/completions,num_concurrent=8,timeout=21600",
        "--gen_kwargs",
        "temperature=0.9,top_p=1.0,top_k=-1,max_gen_toks=64000",
        "--apply_chat_template",
        "--log_samples",
        "--output_path",
        str(destination),
    ]
    cli_evaluate()
    (result,) = destination.rglob("results_*.json")
    data = json.loads(result.read_text())
    counts = data["n-samples"][task]
    if (counts["original"], counts["effective"], counts["timeout"]) != (size, size, 0):
        raise ValueError("Missing or timed out samples")
    rate = data["results"][task][f"exact_match,{metric}"]
    print(task, metric, round(rate * size), size, rate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "generate", "score"])
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("responses"))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--task", choices=TASKS)
    args = parser.parse_args()
    if (args.action == "score") != bool(args.task):
        parser.error("Use --task only for scoring, once for each task")
    cases = {t: load(args.inputs, t) for t in TASKS}
    print("Verified 500 MATH and 198 GPQA requests")
    if args.action == "generate":
        generate(args, cases)
    if args.action == "score":
        score(args, cases)


if __name__ == "__main__":
    main()
