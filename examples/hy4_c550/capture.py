# SPDX-License-Identifier: Apache-2.0
"""Rebuild and audit the fixed HY4 C64 P4096/O256 rank-zero workload."""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Barrier
from urllib.request import ProxyHandler, Request, build_opener

MODEL = "hy4-preview"
TEXT = (
    "A distributed inference service receives varied technical questions. "
    "Explain the design, verify assumptions, compare alternatives, and provide "
    "a precise implementation with deterministic validation steps. "
)
PROMPT_SHA = "79349d0be51ee82254691a867c8184ea0781df9f9424337582c3495cdf9a8552"
GRAPH_SIZES = {
    "current": [1, 2, 4, 8, 16, 17, 19, 32, 64],
    "reference": [1, 2, 4, 8, 16, 19, 32, 64],
}
PHASES = ("warmup", "measured")


def encode(data):
    return json.dumps(data, separators=(",", ":")).encode()


def prompt_bytes(tokens):
    # Match the native prompt file including the final newline.
    raw = encode(tokens[:4096]) + b"\n"
    if sha256(raw).hexdigest() != PROMPT_SHA:
        raise ValueError("Unexpected 4096-token input. Check the HY4 tokenizer.")
    return raw


def request_bytes(raw):
    return encode(
        dict(
            model=MODEL,
            prompt=json.loads(raw),
            max_tokens=256,
            temperature=0,
            ignore_eos=True,
            seed=0,
        )
    )


def query(base, route, body):
    req = Request(base + route, body, {"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(req, timeout=28800) as res:
        return res.read()


def check_config(config):
    graphs = config["graphs"]
    if (
        config["rank"] != 0
        or graphs not in GRAPH_SIZES
        or config["sizes"] != GRAPH_SIZES[graphs]
    ):
        raise ValueError("Expected the PP0 launch settings for the selected graphs")
    return graphs


def batch(base, body):
    barrier = Barrier(64, timeout=60)

    def one(index):
        barrier.wait()
        raw = query(base, "/v1/completions", body)
        data = json.loads(raw)
        usage = data["usage"]
        lengths = usage["prompt_tokens"], usage["completion_tokens"]
        reason = data["choices"][0]["finish_reason"]
        if lengths != (4096, 256) or reason != "length":
            raise ValueError(f"Unexpected completion for request {index}")
        return dict(
            index=index,
            response_id=data["id"],
            prompt_tokens=lengths[0],
            completion_tokens=lengths[1],
            finish_reason=reason,
            request_sha256=sha256(body).hexdigest(),
        )

    with ThreadPoolExecutor(max_workers=64) as pool:
        return list(pool.map(one, range(64)))


def verify(out):
    meta = json.loads((out / "window.json").read_bytes())
    graphs = check_config(meta["config"])
    raw = (out / "prompt_token_ids.json").read_bytes()
    if sha256(raw).hexdigest() != PROMPT_SHA or meta["prompt_sha256"] != PROMPT_SHA:
        raise ValueError("Changed prompt")
    digest = sha256(request_bytes(raw)).hexdigest()
    seen = set()
    for phase in PHASES:
        data = (out / (phase + ".json")).read_bytes()
        rows = json.loads(data)
        ids = {row["response_id"] for row in rows}
        if (
            sha256(data).hexdigest() != meta["receipts"][phase]
            or [r["index"] for r in rows] != list(range(64))
            or len(ids) != 64
            or not ids.isdisjoint(seen)
            or any(
                not r["response_id"]
                or (r["prompt_tokens"], r["completion_tokens"]) != (4096, 256)
                or r["finish_reason"] != "length"
                or r["request_sha256"] != digest
                for r in rows
            )
        ):
            raise ValueError(f"Invalid {phase} receipts")
        seen.update(ids)
    print("Verified", graphs, "warmup 64 measured 64", PROMPT_SHA)


def capture(base, out, trace):
    config = json.loads((trace / "trace-settings.json").read_bytes())
    check_config(config)
    out.mkdir()
    # The server tokenizer and the local preflight must reproduce the same bytes.
    payload = encode(dict(model=MODEL, prompt=TEXT * 256, add_special_tokens=True))
    raw = prompt_bytes(json.loads(query(base, "/tokenize", payload))["tokens"])
    (out / "prompt_token_ids.json").write_bytes(raw)
    body = request_bytes(raw)
    warmup = batch(base, body)
    (out / "warmup.json").write_bytes(encode(warmup))
    query(base, "/start_profile", b"{}")
    try:
        measured = batch(base, body)
    finally:
        query(base, "/stop_profile", b"{}")
    (out / "measured.json").write_bytes(encode(measured))
    receipts = {
        p: sha256((out / (p + ".json")).read_bytes()).hexdigest() for p in PHASES
    }
    meta = dict(config=config, prompt_sha256=PROMPT_SHA, receipts=receipts)
    (out / "window.json").write_text(json.dumps(meta, indent=2) + "\n")
    verify(out)


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Use client.sh prompt, capture or verify-window")
    command, path = sys.argv[1], Path(sys.argv[2])
    if command == "prompt":
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(path))
        prompt_bytes(tok.encode(TEXT * 256, add_special_tokens=True).ids)
        print("Verified 4096 tokens", PROMPT_SHA)
    elif command == "verify-window":
        verify(path)
    else:
        trace = os.environ.get("HY4_TRACE_DIR") or os.environ.get("TRACE_DIR")
        if not trace:
            raise SystemExit(
                "Set HY4_TRACE_DIR or TRACE_DIR to the PP0 trace directory"
            )
        capture(command.rstrip("/"), path, Path(trace))


if __name__ == "__main__":
    main()
