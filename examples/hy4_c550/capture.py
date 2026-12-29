# SPDX-License-Identifier: Apache-2.0
"""Replay a C64 P4096/O256 text window on a profiler-enabled endpoint."""

import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

if len(sys.argv) != 3:
    raise SystemExit("Usage: capture.py http://PP0:8058 NEW_RESULTS_DIR")
base = sys.argv[1].rstrip("/")
out = Path(sys.argv[2])
out.mkdir()


def query(suffix, obj):
    req = Request(
        base + suffix, json.dumps(obj).encode(), {"Content-Type": "application/json"}
    )
    with build_opener(ProxyHandler({})).open(req, timeout=28800) as res:
        return res.read()


def one(idx):
    prompt = random.Random(43 + idx).choices(range(1024, 8192), k=4096)
    raw = query(
        "/v1/completions",
        dict(
            model="hy4-preview",
            prompt=prompt,
            temperature=0,
            add_special_tokens=False,
            ignore_eos=True,
            min_tokens=256,
            max_tokens=256,
        ),
    )
    data = json.loads(raw)
    counts = data["usage"]
    if (counts["prompt_tokens"], counts["completion_tokens"]) != (4096, 256):
        raise ValueError("unexpected token usage")
    return counts


def batch(phase):
    with ThreadPoolExecutor(max_workers=64) as pool:
        rows = list(pool.map(one, range(64)))
    (out / (phase + ".json")).write_text(json.dumps(rows, indent=2))


batch("warmup")
query("/start_profile", {})
try:
    batch("measured")
finally:
    query("/stop_profile", {})
