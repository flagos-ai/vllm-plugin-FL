# SPDX-License-Identifier: Apache-2.0
"""Prepare GLM requests or grade a frozen set of receipts in the offline FlagEval image."""

import argparse
import copy
import hashlib
import json
import math
import os
import socket
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get("EVAL_DIR", "/work"))
MODEL = "glm52"
ENDPOINT = os.environ.get("EVAL_ENDPOINT", "http://127.0.0.1:9840/v1/chat/completions")
SESSION = os.environ.get("EVAL_SESSION", "")
EXPECTED_PAYLOADS = {
    "gpqa_diamond_generative_cot": "9f077936a08e19a1967889a560d8eac0793c8d98dcecb39cb930569d269762b5",
    "math_500": "64cc5bad6d6c8770b81f269f8defe7d1fd9ce9fa305bf69dec1f30aba31cbd8a",
}
EXPECTED_PROMPTS = {
    "gpqa_diamond_generative_cot": "23072fb24a2502c88c977c70879e5273eba4538277c0736bd5430010c379abe6",
    "math_500": "8539943a479f380d85f7a238d9a81eb2fcb8a60ab002c7f0c6981472d192329a",
}
GEN = {"temperature": 0.9, "top_p": 1.0, "top_k": -1, "max_gen_toks": 64000}
# First filter is the primary acceptance metric. Keep all official filters.
TASKS = {
    "gpqa_diamond_generative_cot": (198, ("strict-match", "flexible-extract"), 171),
    "math_500": (500, ("none",), 457),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def offline(event, args):
    if event == "socket.connect" and args[0].family in (
        socket.AF_INET,
        socket.AF_INET6,
    ):
        raise RuntimeError("offline FlagEval must not make network requests")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def signature(obj):
    return sha(
        json.dumps(
            obj, ensure_ascii=True, sort_keys=True, separators=(",", ":")
        ).encode()
    )


def read(path):
    return json.loads(path.read_bytes())


def pin(path, obj):
    """Publish only a complete file and never silently change an existing request."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8") as tmp:
        json.dump(obj, tmp, ensure_ascii=False, sort_keys=True, indent=2)
        tmp.write("\n")
        tmp.flush()
        # Keep the dataset cache private. Hand only the new file to the
        # owner of the bind mount, without relaxing its 0600 permissions.
        if os.geteuid() == 0:
            owner = ROOT.stat()
            if owner.st_uid != 0:
                os.fchown(tmp.fileno(), owner.st_uid, owner.st_gid)
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            require(
                signature(read(path)) == signature(obj),
                f"existing artifact differs: {path}",
            )


def packet(model, req):
    prompt, gen = req.args
    messages = model.create_message([prompt])
    payload = model._create_payload(
        messages, generate=True, gen_kwargs=copy.deepcopy(gen), seed=model._seed
    )
    require(
        (
            payload["model"],
            payload["max_completion_tokens"],
            payload["temperature"],
            payload["top_p"],
            payload["top_k"],
            payload["seed"],
        )
        == (MODEL, 64000, GEN["temperature"], GEN["top_p"], -1, 1234),
        f"unexpected sampling parameters for {req.doc_id}",
    )
    return payload


def usage_counts(usage):
    values = tuple(
        usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
    )
    require(
        all(type(n) is int and n > 0 for n in values)
        and values[0] + values[1] == values[2],
        "invalid token accounting",
    )
    return values


def answer(raw, task, doc, payload_hash):
    item = json.loads(raw)
    require(
        (item["task"], item["doc_id"], item["payload_sha256"])
        == (task, doc, payload_hash),
        f"wrong receipt for {task}/{doc}",
    )
    require(
        item["session"] == SESSION
        and item["endpoint"] == ENDPOINT
        and item["generation"] == GEN,
        f"receipt from a different run for {task}/{doc}",
    )
    response = item["response"]
    require(
        response["model"] == MODEL and response["object"] == "chat.completion",
        f"wrong API response for {task}/{doc}",
    )
    (choice,) = response["choices"]
    reason = choice["finish_reason"]
    content = choice["message"].get("content")
    _, completion, total = usage_counts(response["usage"])
    require(
        reason in ("stop", "length")
        and completion <= GEN["max_gen_toks"]
        and total <= 67584,
        f"invalid response budget or finish reason for {task}/{doc}",
    )
    if content is None or (isinstance(content, str) and not content.strip()):
        # The glm47 parser separates the final channel. Never grade reasoning text.
        content = ""
    else:
        require(
            isinstance(content, str)
            and content.strip()
            and content.strip().upper() != "<TIMEOUT>",
            f"missing answer or transport timeout for {task}/{doc}",
        )
    require(
        reason != "length" or completion == GEN["max_gen_toks"],
        "early length truncation",
    )
    require(
        "<think>" not in content and "</think>" not in content, "unparsed reasoning"
    )
    return content, response["usage"], reason


class Prepared(Exception):
    """Stop before evaluation when the official request builder has finished."""


def evaluate(task, ids, dest, preparing):
    from lm_eval.__main__ import cli_evaluate
    from lm_eval.models.openai_completions import OpenAIChatCompletion

    request_dir = ROOT / "requests" / task
    request_dir.mkdir(parents=True, exist_ok=True)
    replay, hashes, packets = {}, {}, {}

    def transport(model, requests, **kwargs):
        require(
            len(requests) == len(ids) and sorted(r.doc_id for r in requests) == ids,
            "unexpected document set from FlagEval",
        )
        output = []
        for req in requests:
            i = req.doc_id
            name = f"doc-{i:03d}.json"
            data = packet(model, req)
            packets[i] = signature(data)
            if preparing:
                pin(request_dir / name, data)
                continue
            require(
                signature(read(request_dir / name)) == packets[i],
                f"changed request {i}",
            )
            raw = (ROOT / "receipts" / task / name).read_bytes()
            hashes[i] = sha(raw)
            replay[i] = answer(raw, task, i, packets[i])
            output.append(replay[i][:2])
        require(
            signature(packets) == EXPECTED_PAYLOADS[task],
            "FlagEval request set differs from the reference",
        )
        if preparing:
            raise Prepared
        return output

    # Only intercept transport. Prompt creation, parsing, filtering, metrics,
    # aggregation and sample logging all remain in the pinned FlagEval package.
    OpenAIChatCompletion.generate_until = transport
    sys.argv = [
        "lm_eval",
        "--model",
        "openai-chat-completions",
        "--tasks",
        task,
        "--model_args",
        f"model={MODEL},base_url={ENDPOINT},num_concurrent=2,timeout=21600",
        "--gen_kwargs",
        ",".join(f"{k}={v}" for k, v in GEN.items()),
        "--apply_chat_template",
        "--output_path",
        str(dest),
        "--log_samples",
    ]
    if not preparing:
        sys.argv += ["--doc_ids", ",".join(map(str, ids))]
    try:
        cli_evaluate()
    except Prepared:
        require(
            preparing and len(packets) == len(ids), "request preparation incomplete"
        )
        return dict(
            task=task,
            count=len(packets),
            model=MODEL,
            session=SESSION,
            generation=GEN,
            payloads_sha256=signature(packets),
        )
    require(not preparing, "FlagEval bypassed the request builder")
    return verify(task, ids, dest, replay, hashes, packets)


def verify(task, ids, dest, replay, hashes, packets):
    size, filters, minimum = TASKS[task]
    primary = filters[0]
    (result,) = dest.rglob("results_*.json")
    (samples,) = dest.rglob(f"samples_{task}_*.jsonl")
    data = read(result)
    cfg = data["config"]
    args = dict(pair.split("=", 1) for pair in cfg["model_args"].split(","))
    require(
        cfg["model"] == "openai-chat-completions"
        and args["model"] == MODEL
        and args["base_url"] == ENDPOINT
        and cfg["gen_kwargs"] == GEN,
        "unexpected FlagEval config",
    )
    counts = data["n-samples"][task]
    require(
        (counts["original"], counts["effective"], counts["timeout"])
        == (size, len(ids), 0),
        f"incorrect document counts: {counts}",
    )
    by_doc = {i: {} for i in ids}
    prompts = {}
    # Read bytes by LF. Unicode line separators inside answers are not JSONL delimiters.
    with samples.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            i, key = row["doc_id"], row["filter"]
            require(
                i in by_doc and key in filters and key not in by_doc[i],
                "duplicate or invalid sample",
            )
            text, usage, _ = replay[i]
            prompts[i] = row["prompt_hash"]
            require(
                row["timeout"] is False
                and row["resps"] == [[text]]
                and usage_counts(row["usage"]) == usage_counts(usage),
                f"unmatched sample for {i}/{key}",
            )
            value = row["exact_match"]
            require(
                value in (0, 1) and (text or value == 0), f"invalid grade for {i}/{key}"
            )
            by_doc[i][key] = int(value)
    require(
        signature(prompts) == EXPECTED_PROMPTS[task], "different FlagEval prompt set"
    )
    scores = {}
    for key in filters:
        correct = sum(row[key] for row in by_doc.values())
        value = data["results"][task][f"exact_match,{key}"]
        require(
            math.isclose(value, correct / len(ids)), f"aggregate mismatch for {key}"
        )
        scores[key] = dict(correct=correct, exact_match=value)
    finish = Counter(entry[2] for entry in replay.values())
    correct = scores[primary]["correct"]
    return dict(
        task=task,
        model=MODEL,
        endpoint=ENDPOINT,
        count=len(ids),
        total=size,
        primary=primary,
        correct=correct,
        scores=scores,
        by_doc=by_doc,
        minimum_correct=minimum,
        passed=(correct >= minimum if len(ids) == size else None),
        truncated=finish["length"],
        finish=dict(finish),
        session=SESSION,
        generation=GEN,
        blank_final=sum(not entry[0] for entry in replay.values()),
        blank_after_length=sum(
            not entry[0] and entry[2] == "length" for entry in replay.values()
        ),
        completion_tokens=sum(
            entry[1]["completion_tokens"] for entry in replay.values()
        ),
        receipt_sha256=hashes,
        payload_sha256=packets,
        official_files={p.name: sha(p.read_bytes()) for p in (result, samples)},
    )


def run(action, task):
    require(SESSION, "Use evaluate.sh to create a new evaluation session")
    ids = list(range(TASKS[task][0]))
    if action == "prepare":
        with tempfile.TemporaryDirectory() as temp:
            return evaluate(task, ids, Path(temp), True)
    result = ROOT / "scores" / task
    result.mkdir(parents=True, exist_ok=False)
    report = evaluate(task, ids, result / "official", False)
    pin(result / "verified.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score"))
    parser.add_argument("task", choices=TASKS)
    options = parser.parse_args()
    os.environ.update(
        HF_DATASETS_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        OPENAI_API_KEY="EMPTY",
        HF_DATASETS_CACHE="/root/.cache/huggingface/datasets",
        LMEVAL_DATASET_DOWNLOAD_PATH="/app/lm_eval/tasks",
        NO_PROXY="*",
        no_proxy="*",
    )
    sys.addaudithook(offline)
    report = run(options.action, options.task)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k
                not in ("by_doc", "payload_sha256", "receipt_sha256", "official_files")
            }
        ),
        flush=True,
    )

    if options.action == "score" and not report["passed"]:
        raise SystemExit("Full-set accuracy below target")
