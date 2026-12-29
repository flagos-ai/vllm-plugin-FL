# SPDX-License-Identifier: Apache-2.0
"""Download or verify the public wc81a checkpoint or LibriSpeech test-clean."""

import argparse
import hashlib
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

MODEL = "https://huggingface.co/openai/whisper-large-v3/resolve/06f233fe06e710322aca913c1bc4249a0d71fce1"
LIBRI = "https://www.openslr.org/resources/12/test-clean.tar.gz"
LIBRI_SHA = "39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23"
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


def corpus(dest, check_only):
    archive = dest / "test-clean.tar.gz"
    fetch(LIBRI, archive, LIBRI_SHA, check_only)
    target = dest / "LibriSpeech/test-clean"
    with tarfile.open(archive, "r:gz") as tar:
        clips = [
            m
            for m in tar
            if m.isfile()
            and m.name.endswith(".flac")
            and m.name.startswith("LibriSpeech/test-clean/")
        ]
        if len({m.name for m in clips}) != 2620:
            raise ValueError("Invalid test-clean archive")
        if not check_only and not target.exists():
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                tar.extractall(tmp, members=clips, filter="data")
                target.parent.mkdir(parents=True, exist_ok=True)
                (Path(tmp) / "LibriSpeech/test-clean").rename(target)
        if len(list(target.rglob("*.flac"))) != 2620:
            raise ValueError("Expected 2620 test-clean recordings")
        for item in clips:
            with tar.extractfile(item) as source:
                verify(dest / item.name, hashlib.sha256(source.read()).hexdigest())
    print(f"TEST_CLEAN={target}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", choices=["model", "test-clean"])
    p.add_argument(
        "output", type=Path, help="Target MODEL_PATH or LibriSpeech parent directory"
    )
    p.add_argument("--check-only", action="store_true", help="Never use the network")
    args = p.parse_args()
    fn = model if args.input == "model" else corpus
    fn(args.output.resolve(), args.check_only)


if __name__ == "__main__":
    main()
