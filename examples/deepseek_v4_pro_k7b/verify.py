# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Check four worker receipt directories, or capture an explicit 4K profiling window."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Barrier
from urllib.request import ProxyHandler, Request, build_opener

MODEL = "deepseek-v4-pro-0813-perf"
NATIVE_PROMPT = "f77f99a7a34a317cf1edb709efbcf2c6a9d0b98ef700c1692a032eed17ed82dc"


def check(directories):
    if len(directories) != 4:
        raise ValueError("Supply four worker receipt directories")
    records = []
    for path in directories:
        group = [json.loads(f.read_text()) for f in path.glob("rank-*.json")]
        if len(group) != 8 or len({r["pid"] for r in group}) != 8:
            raise ValueError(f"Expected eight workers on {path}")
        records.extend(group)
    if sorted(r["rank"] for r in records) != list(range(32)):
        raise ValueError("Missing or duplicated pipeline ranks")
    for row in records:
        if (
            row["world_size"] != 32
            or len(set(row["groups"])) != 24
            or len(row["source_sha256"]) != 4
        ):
            raise ValueError("Incomplete K7b dispatch registration")
        if any(row[k] != records[0][k] for k in ("profile", "groups", "source_sha256")):
            raise ValueError(
                "Inconsistent K7b profile, operator groups or runtime sources"
            )
    print("Verified", records[0]["profile"], "32 workers")


TOKENIZER_SHA = "8421075aceec0741baf15179b6c337f443f9029e53ea88d8c1e909dd0d69b70b"
# Synthetic repeated text used by the native coverage client. Avoid shipping
# either a tokenizer or an opaque, machine-specific list of token IDs.
PROMPT = (
    "A distributed inference service receives varied technical questions. "
    "Explain the design, verify assumptions, compare alternatives, and provide "
    "a precise implementation with deterministic validation steps. "
)


def tokenizer(path):
    from tokenizers import Tokenizer

    raw = path.read_bytes()
    if sha256(raw).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Expected the matching W8A8 tokenizer.json")
    return Tokenizer.from_buffer(raw)


def build_prompt(path):
    tokens = tokenizer(path).encode(PROMPT * 256, add_special_tokens=True).ids[:4096]
    raw = (json.dumps(tokens, separators=(",", ":")) + "\n").encode()
    if len(tokens) != 4096 or sha256(raw).hexdigest() != NATIVE_PROMPT:
        raise ValueError("The regenerated native prompt does not match the reference")
    return raw


def trace(args):
    tokens = json.loads(
        args.prompt.read_bytes() if args.prompt else build_prompt(args.tokenizer)
    )
    normalized = (json.dumps(tokens, separators=(",", ":")) + "\n").encode()
    if len(tokens) != 4096 or sha256(normalized).hexdigest() != NATIVE_PROMPT:
        raise ValueError(
            "Supply the same 4096 native prompt token IDs as the reference window"
        )
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)

    def send(route, body=None):
        url = f"http://127.0.0.1:{args.port}" + route
        data = None if body is None else json.dumps(body).encode()
        request = Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="GET" if route == "/metrics" else "POST",
        )
        with build_opener(ProxyHandler({})).open(request, timeout=28800) as res:
            return res.read()

    def run(phase):
        gate = Barrier(64, timeout=60)

        def one(index):
            gate.wait()
            response = send(
                "/v1/completions",
                {
                    "model": MODEL,
                    "prompt": tokens,
                    "max_tokens": 256,
                    "temperature": 0,
                    "ignore_eos": True,
                    "seed": 0,
                },
            )
            usage = json.loads(response)["usage"]
            if (usage["prompt_tokens"], usage["completion_tokens"]) != (4096, 256):
                raise ValueError("Unexpected token counts in trace window")
            return {
                "index": index,
                "response_sha256": sha256(response).hexdigest(),
                "usage": usage,
            }

        with ThreadPoolExecutor(max_workers=64) as pool:
            rows = list(pool.map(one, range(64)))
        (args.output / (phase + ".json")).write_text(json.dumps(rows))
        (args.output / (phase + ".metrics")).write_bytes(send("/metrics"))

    run("warmup")
    send("/start_profile")
    try:
        run("capture")
    finally:
        send("/stop_profile")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="mode")
    workers = commands.add_parser("workers")
    workers.add_argument("directories", nargs=4, type=Path)
    prompt = commands.add_parser(
        "prompt", help="Reconstruct and check the 4096-token native prompt offline"
    )
    prompt.add_argument("--tokenizer", type=Path, required=True)
    prompt.add_argument("--output", type=Path, required=True)
    capture = commands.add_parser(
        "capture", help="Send 64 warmup requests and 64 traced requests"
    )
    source = capture.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", type=Path)
    source.add_argument("--tokenizer", type=Path)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.mode == "prompt":
        data = build_prompt(args.tokenizer)
        with args.output.open("xb") as dest:
            dest.write(data)
        print("Verified native prompt", NATIVE_PROMPT)
    elif args.mode == "workers":
        check(args.directories)
    else:
        trace(args)


if __name__ == "__main__":
    main()
