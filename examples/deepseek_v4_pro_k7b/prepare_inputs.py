# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Produce the exact K7b workload from authorized FlagEval tasks without a server.

The FlagEval container prepares one task at a time. The native vLLM image
renders message lists locally and checks all 698 request hashes. Neither
stage loads model weights, generates completions or opens a connection.
"""

import argparse
import copy
import json
import os
import runpy
import sys
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from accuracy import MODEL, ORDER, TASKS, budget, load, signature
from verify import build_prompt, tokenizer

# Original comparison cohort IDs are part of the workload specification.
PAIRED = {
    "math_500": [31, 33, 96, 130, 154, 155, 179, 186],
    "gpqa_diamond_generative_cot": [8, 17, 20, 79, 117, 123, 126, 130],
}
SEED = "b21961d080a4f6c80da8aeef1c0ce91e54e70ad24705e50954203481d5b35b03"
PAYLOADS = {
    "math_500": "a257e6d2f5341c4cc0f86ec8d554688017b9b4a0cfd4a83a89fa67b1e736d67f",
    "gpqa_diamond_generative_cot": "972dfe26a59eb4994b667fa96dd8297b66514ec1d7057a5fa5fd9a02a20e7414",
}


def order_bytes():
    groups = {}
    for task, (n, _, _) in TASKS.items():
        fixed = PAIRED[task]
        pool = sorted(
            set(range(n)) - set(fixed),
            key=lambda i, t=task: sha256(f"{SEED}/{t}/{i}".encode()).digest(),
        )
        groups[task] = {"paired": fixed, "sample": pool[:48], "remaining": pool[48:]}
    raw = (json.dumps(groups, indent=2) + "\n").encode()
    if sha256(raw).hexdigest() != ORDER:
        raise ValueError("Incorrect cohort order")
    return raw


def save(path, obj):
    raw = (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode()
    with path.open("xb") as stream:
        stream.write(raw)
        # FlagEval uses its bundled task cache as root. Keep newly created
        # files private and readable by the caller of the offline renderer.
        if os.geteuid() == 0 and "DSV4_INPUT_UID" in os.environ:
            os.fchown(
                stream.fileno(),
                int(os.environ["DSV4_INPUT_UID"]),
                int(os.environ["DSV4_INPUT_GID"]),
            )
    return sha256(raw).hexdigest()


def prepare(out, task):
    os.environ.update(
        HF_DATASETS_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        OPENAI_API_KEY="EMPTY",
        LMEVAL_DATASET_DOWNLOAD_PATH="/app/lm_eval/tasks",
    )
    from lm_eval.__main__ import cli_evaluate
    from lm_eval.models.openai_completions import OpenAIChatCompletion
    from lm_eval.utils import hash_string

    size = TASKS[task][0]

    class PacketsReady(Exception):
        pass

    def collect(model, requests, **kwargs):
        if sorted(r.doc_id for r in requests) != list(range(size)):
            raise ValueError(f"Unexpected FlagEval doc IDs: {task}")
        rows = {}
        for req in requests:
            prompt, gen = req.args
            messages = model.create_message([prompt])
            packet = model._create_payload(
                messages, generate=True, gen_kwargs=copy.deepcopy(gen), seed=model._seed
            )
            rows[req.doc_id] = {"prompt_hash": hash_string(prompt), "payload": packet}
        hashes = {key: signature(item["payload"]) for key, item in rows.items()}
        if signature(hashes) != PAYLOADS[task]:
            raise ValueError(
                f"Different FlagEval task, dataset or sampling configuration: {task}"
            )
        save(out / (task + ".prepared.json"), rows)
        raise PacketsReady()

    OpenAIChatCompletion.generate_until = collect
    with TemporaryDirectory() as tmp:
        sys.argv = [
            "lm_eval",
            "--model",
            "openai-chat-completions",
            "--tasks",
            task,
            "--model_args",
            f"model={MODEL},base_url=http://127.0.0.1:1/v1/chat/completions,num_concurrent=8,timeout=21600",
            "--gen_kwargs",
            "temperature=0.9,top_p=1.0,top_k=-1,max_gen_toks=64000",
            "--apply_chat_template",
            "--output_path",
            tmp,
        ]
        try:
            cli_evaluate()
        except PacketsReady:
            print("Offline packet preparation complete", task, size)
            return
        raise ValueError("FlagEval request preparation was not invoked")


def finalize(out, path):
    spec = find_spec("vllm")
    if not spec or not spec.origin:
        raise RuntimeError("Run this step in the pinned native image")
    module = Path(spec.origin).parent / "tokenizers" / "deepseek_v4_encoding.py"
    encode = runpy.run_path(str(module))["encode_messages"]
    tok = tokenizer(path)
    with (out / "native_prompt.json").open("xb") as f:
        f.write(build_prompt(path))
    with (out / "sample-order.json").open("xb") as f:
        f.write(order_bytes())
    for task, (n, _, digest) in TASKS.items():
        source = json.loads((out / (task + ".prepared.json")).read_bytes())
        folder = out / "protocol" / task
        folder.mkdir(parents=True, exist_ok=False)
        docs = {}
        for doc in range(n):
            row = source[str(doc)]
            packet = row["payload"]
            request = signature(packet)
            text = encode(
                copy.deepcopy(packet["messages"]),
                thinking_mode="thinking",
                drop_thinking=True,
                reasoning_effort="high",
            )
            count = len(tok.encode(text, add_special_tokens=False).ids)
            packet["max_completion_tokens"] = budget(task, doc, count)
            file_sha = save(folder / f"doc-{doc:03d}.json", packet)
            docs[str(doc)] = {
                "actual_sha256": signature(packet),
                "file_sha256": file_sha,
                "prompt_hash": row["prompt_hash"],
                "prompt_tokens": count,
                "requested_sha256": request,
            }
        if signature(docs) != digest:
            raise ValueError(
                f"Mismatched request, token count or prompt identity for {task}"
            )
        save(
            folder.with_suffix(".json"),
            dict(task=task, count=n, samples_sha256=ORDER, docs=docs),
        )
        load(out, task)
        print("Verified offline requests", task, n)
    print("Verified native coverage prompt and 698 evaluation requests; no generation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--task", choices=TASKS)
    actions.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()

    def offline(event, _args):
        if event == "socket.connect":
            raise RuntimeError("Offline packet preparation attempted a network call")

    sys.addaudithook(offline)
    os.umask(0o077)
    if args.task:
        prepare(args.out, args.task)
    else:
        finalize(args.out, args.tokenizer)


if __name__ == "__main__":
    main()
