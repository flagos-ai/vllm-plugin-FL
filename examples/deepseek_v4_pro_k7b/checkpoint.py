# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Locate the pinned W8A8 checkpoint on ModelScope. By default read only metadata.

Use --download /absolute/model/path only with a valid license and enough disk
space for 1.66 TB. Interrupted transfers resume from private .part files.
Use --verify /absolute/model/path for an explicit full SHA256 scan.
Serving performs the faster three-file and shard-presence check separately.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from urllib.request import urlopen

MODEL = "metax-tech/DeepSeek-V4-Pro-0813-W8A8"
REVISION = "1c0991579b2a8c869e35c8cdb4b6e4e517b2d386"
MANIFEST = "f402c7faabea4750a4342a8db721ab23677e8a50ed0e9f9d13e2dc2cba09eaff"
SITE = "https://modelscope.cn"


def manifest():
    url = f"{SITE}/api/v1/models/{MODEL}/repo/files?Recursive=true&Revision={REVISION}&PageSize=1000"
    with urlopen(url, timeout=30) as response:
        records = json.load(response)["Data"]["Files"]
    rows = sorted((r["Path"], r["Size"], r["Sha256"]) for r in records)
    raw = json.dumps(rows, separators=(",", ":")).encode()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("The ModelScope release listing does not match this PR")
    return rows


def present(path):
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"Expected a regular file: {path}")
    return path.exists()


def check(path, size, expected):
    if path.stat().st_size != size:
        raise ValueError(f"Incomplete file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as src:
        while chunk := src.read(8 * 1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Digest mismatch: {path}")


def run(root, rows, download):
    if not root.is_absolute():
        raise ValueError("Supply an absolute model directory")
    if download:
        import fcntl

        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        guard = os.open(root, os.O_DIRECTORY)
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fetch(root, rows)
        finally:
            os.close(guard)
    else:
        for name, size, digest in rows:
            path = root / name
            if not present(path):
                raise FileNotFoundError(path)
            check(path, size, digest)


def fetch(root, rows):
    pending = []
    space = 0
    for name, size, digest in rows:
        path = root / name
        if present(path):
            check(path, size, digest)
            continue
        part = root / ("." + name + ".part")
        offset = part.stat().st_size if present(part) else 0
        if offset > size:
            raise ValueError(f"Oversized partial file: {part}")
        pending.append((path, part, offset, size, digest))
        space += size - offset
    if shutil.disk_usage(root).free < space:
        raise OSError(f"At least {space} more bytes needed on {root}")
    for path, part, offset, size, digest in pending:
        if offset < size:
            subprocess.run(
                [
                    "curl",
                    "-q",
                    "--fail",
                    "--location",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--retry",
                    "4",
                    "--continue-at",
                    "-",
                    "--output",
                    str(part),
                    f"{SITE}/models/{MODEL}/resolve/{REVISION}/{path.name}",
                ],
                check=True,
            )
        check(part, size, digest)
        os.link(part, path)
        part.unlink()
        print("Verified", path.name, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--download", type=Path)
    mode.add_argument("--verify", type=Path)
    args = p.parse_args()
    rows = manifest()
    print(f"{SITE}/models/{MODEL}", REVISION)
    print("Pinned metadata:", len(rows), "files,", sum(r[1] for r in rows), "bytes")
    if args.download or args.verify:
        os.umask(0o077)
        run(args.download or args.verify, rows, args.download is not None)
        print("Checkpoint files verified")


if __name__ == "__main__":
    main()
