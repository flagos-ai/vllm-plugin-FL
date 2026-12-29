# SPDX-License-Identifier: Apache-2.0
"""Download or verify the pinned public E1 checkpoint or MTEB files."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

MODEL = "https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B/resolve/2c4565515e0f265c6511776e7193b22c0968ddc7"
REVISIONS = {
    "scifact": "cf10ab6856b15b0e670ef8ae5dae4e266c12d035",
    "arguana": "6c1bcf74b13dfd823aff056b79d4d93e702f19c7",
}
HERE = Path(__file__).resolve().parent


def verify(file, expected):
    with file.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch: {file}")


def fetch(url, target, expected, check_only):
    if check_only or target.exists():
        verify(target, expected)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            file = Path(tmp) / target.name
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--proto",
                    "=https",
                    "--connect-timeout",
                    "30",
                    "-o",
                    str(file),
                    url,
                ],
                check=True,
            )
            verify(file, expected)
            os.link(file, target)
    print(f"SHA256 OK  {target}", flush=True)


def model(dest, check_only):
    for line in (HERE / "checkpoint.sha256").read_text().splitlines():
        sha, name = line.split()
        fetch(f"{MODEL}/{name}", dest / name, sha, check_only)


def retrieval(dest, check_only):
    for name, sha in json.loads((HERE / "reference.json").read_bytes())[
        "datasets"
    ].items():
        repo, path = name.split("/", 1)
        url = f"https://huggingface.co/datasets/mteb/{repo}/resolve/{REVISIONS[repo]}/{path}"
        fetch(url, dest / name, sha, check_only)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", choices=["model", "retrieval"])
    p.add_argument("output", type=Path, help="Target MODEL_DIR or MTEB_DIR")
    p.add_argument("--check-only", action="store_true", help="Never use the network")
    args = p.parse_args()
    fn = model if args.input == "model" else retrieval
    fn(args.output.resolve(), args.check_only)


if __name__ == "__main__":
    main()
