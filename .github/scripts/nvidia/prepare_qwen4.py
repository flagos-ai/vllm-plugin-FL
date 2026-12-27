# Copyright (c) 2026 BAAI. All rights reserved.
"""Resolve the BF16 checkpoint for a single H20 E2E job."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

MODEL = "Qwen4-35B-A3B"
REVISION = "be841953a262e728c8cee0ce171d052a070ad512"
BASE = f"https://modelscope.cn/models/Qwen/{MODEL}/resolve/{REVISION}"
MANIFEST = Path(__file__).with_name("qwen4-bf16.sha256")
INDEX = "model.safetensors.index.json"


def manifest():
    files = {}
    for line in MANIFEST.read_text().splitlines():
        digest, size, name = line.split()
        if Path(name).name != name or name in (".", "..") or name in files:
            raise ValueError(f"Invalid manifest entry {name}")
        files[name] = (digest, int(size))
    return files


def validate(root, files):
    config = json.loads((root / "config.json").read_text())
    if (
        config.get("model_type") != "qwen4_moe"
        or config.get("quantization_config")
        or config.get("text_config", {}).get("dtype") != "bfloat16"
    ):
        raise ValueError(f"Expected unquantized {MODEL}")
    shards = set(json.loads((root / INDEX).read_text())["weight_map"].values())
    if shards != {name for name in files if name.endswith(".safetensors")}:
        raise ValueError("Unexpected Qwen4 BF16 shard index")
    for name in shards:
        if (root / name).stat().st_size != files[name][1]:
            raise ValueError(f"Wrong size for {name}")


def fetch(path, digest, size):
    subprocess.run(
        [
            "curl",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--proto",
            "=https",
            "--connect-timeout",
            "20",
            "--retry",
            "3",
            "--limit-rate",
            "24M",
            "--speed-limit",
            "1024",
            "--speed-time",
            "90",
            "--max-filesize",
            str(size),
            "--max-time",
            "1800",
            "--output",
            str(path),
            f"{BASE}/{path.name}",
        ],
        check=True,
    )
    verify(path, digest, size)


def verify(path, digest, size, *, mounted=False):
    # These three files in the upstream BF16 release use CRLF on one hub
    # and LF on the other. Never transform weights or downloaded bytes.
    if mounted and path.name in {
        "LICENSE",
        "encoding_qwen4.py",
        "tokenization_qwen4.py",
    }:
        if path.stat().st_size > 2 * size:
            raise ValueError(f"Wrong size for {path.name}")
        data = path.read_bytes().replace(b"\r\n", b"\n")
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Integrity check failed for {path.name}")
        return
    if path.stat().st_size != size:
        raise ValueError(f"Wrong size for {path.name}")
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            hasher.update(chunk)
    checksum = hasher.hexdigest()
    if checksum != digest:
        raise ValueError(f"Integrity check failed for {path.name}")
    print(f"Verified {path.name}", flush=True)


def prepare(models):
    files = manifest()
    for root in (models / "Qwen" / MODEL, models / MODEL, models / "qwen" / MODEL):
        if root.is_dir():
            validate(root, files)
            for name, (digest, size) in files.items():
                verify(root / name, digest, size, mounted=True)
            return root
    # Never populate, replace or delete content on the shared models mount.
    tmp = Path(tempfile.mkdtemp(prefix="fl-h20-"))
    required = sum(size for _, size in files.values())
    if shutil.disk_usage(tmp).free < required + 20 * 1024**3:
        raise RuntimeError(
            f"Insufficient scratch space. Mount Qwen/{MODEL} under {models}."
        )
    root = tmp / MODEL
    root.mkdir()
    print(f"Preparing Qwen/{MODEL}@{REVISION} in job scratch", flush=True)
    # Verify the pinned endpoint before scheduling any large transfers.
    fetch(root / "config.json", *files["config.json"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(fetch, root / name, digest, size)
            for name, (digest, size) in files.items()
            if name != "config.json"
        ]
        try:
            for job in as_completed(jobs):
                job.result()
        finally:
            for job in jobs:
                job.cancel()
    validate(root, files)
    return root


if __name__ == "__main__":
    model = prepare(Path("/data/models"))
    with Path(os.environ["GITHUB_ENV"]).open("a") as env:
        print(f"FL_CI_QWEN4_BF16={model}", file=env)
