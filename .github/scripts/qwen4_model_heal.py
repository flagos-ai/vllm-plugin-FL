#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DEBUG PROBE: populate Qwen4-35B-A3B on local CI model storage.

Never merge this script. The public checkpoint has 33 shards and is about
106 GiB. Downloads are pinned to a Hugging Face revision, serialized per
machine with flock, and validated before writing a completion marker.

Only local ext4/xfs storage is writable by this probe. Network filesystems
are inspected and skipped: writing through a runner's shared model mount
would change the model repository visible to unrelated jobs.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
MODEL = "Qwen4-35B-A3B"
MARKER = ".qwen4-model-heal.complete"
MIRROR = "https://hf-mirror.com"
PROXY_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)
SHARDS = tuple(f"model-{index:05d}-of-00033.safetensors" for index in range(1, 34))
GIB = 1024**3


def unescape_mount(value: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), value)


def mount_for(path: Path) -> dict[str, str]:
    """Return the effective mount for path using this process's mountinfo."""
    target = str(path.resolve())
    best: tuple[int, dict[str, str]] | None = None
    with open("/proc/self/mountinfo") as stream:
        for line in stream:
            left, right = line.rstrip("\n").split(" - ", 1)
            fields = left.split()
            mountpoint = unescape_mount(fields[4])
            if target == mountpoint or target.startswith(mountpoint.rstrip("/") + "/"):
                if best is None or len(mountpoint) > best[0]:
                    fs_type, source, super_options = right.split()[:3]
                    best = (
                        len(mountpoint),
                        {
                            "mountpoint": mountpoint,
                            "fstype": fs_type,
                            "source": unescape_mount(source),
                            "options": fields[5].split(",") + super_options.split(","),
                        },
                    )
    if best is None:
        raise RuntimeError(f"No mount found for {target}")
    return best[1]


def fingerprint(dest: Path) -> str:
    storage = mount_for(dest)
    paths = [dest.parent, dest]
    details = []
    for path in paths:
        try:
            stat = path.stat()
            details.append(f"{path}:dev={stat.st_dev}:ino={stat.st_ino}:mtime={stat.st_mtime_ns}")
        except FileNotFoundError:
            details.append(f"{path}:MISSING")
    return " | ".join(
        [
            f"runner={os.uname().nodename}",
            f"storage={storage['fstype']}:{storage['source']}@{storage['mountpoint']}",
            f"options={','.join(storage['options'])}",
            *details,
        ]
    )


def expected_files() -> dict[str, dict]:
    """Return the pinned repository's complete size and content-hash manifest."""
    from huggingface_hub import HfApi

    endpoints = dict.fromkeys(
        [os.environ.get("HF_ENDPOINT", MIRROR), "https://huggingface.co", MIRROR]
    )
    last_error = None
    for endpoint in endpoints:
        try:
            info = HfApi(endpoint=endpoint).model_info(
                REPO, revision=REVISION, files_metadata=True
            )
            files = {}
            for sibling in info.siblings:
                if sibling.size is None:
                    continue
                if sibling.lfs is not None:
                    files[sibling.rfilename] = {
                        "size": sibling.size,
                        "algorithm": "sha256",
                        "digest": sibling.lfs.sha256,
                    }
                else:
                    files[sibling.rfilename] = {
                        "size": sibling.size,
                        "algorithm": "git-sha1",
                        "digest": sibling.blob_id,
                    }
            missing = [shard for shard in SHARDS if shard not in files]
            if missing:
                raise RuntimeError(
                    f"Pinned repository is missing {len(missing)} expected shards"
                )
            print(f"[qwen4-heal] manifest endpoint={endpoint} files={len(files)}", flush=True)
            return files
        except Exception as exc:  # noqa: BLE001 - try the next metadata endpoint
            last_error = exc
            print(f"[qwen4-heal] manifest endpoint={endpoint} failed: {exc}", file=sys.stderr)
    raise RuntimeError(f"Could not fetch the pinned model manifest: {last_error}")


def file_digest(path: Path, algorithm: str, size: int) -> str:
    digest = hashlib.sha1() if algorithm == "git-sha1" else hashlib.sha256()
    if algorithm == "git-sha1":
        digest.update(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def valid_files(dest: Path, expected: dict[str, dict], verify_hashes: bool = True) -> bool:
    if not (dest / "config.json").is_file():
        return False
    try:
        config = json.loads((dest / "config.json").read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict) or config.get("model_type") != "qwen4_moe":
        return False
    for name, metadata in expected.items():
        path = dest / name
        try:
            stat = path.stat()
            if not path.is_file() or stat.st_size != metadata["size"]:
                return False
            if name in SHARDS and stat.st_blocks * 512 < metadata["size"]:
                return False
            if verify_hashes and file_digest(path, metadata["algorithm"], stat.st_size) != metadata["digest"]:
                return False
        except OSError:
            return False
    return True


def complete(dest: Path, expected: dict[str, dict]) -> bool:
    if not (dest / MARKER).is_file():
        return False
    try:
        marker = json.loads((dest / MARKER).read_text())
    except (OSError, ValueError):
        return False
    return (
        isinstance(marker, dict)
        and marker.get("repo") == REPO
        and marker.get("revision") == REVISION
        and marker.get("file_count") == len(expected)
        and valid_files(dest, expected)
    )


def validate_existing(
    dest: Path, expected: dict[str, dict], verify_hashes: bool = True
) -> bool:
    if not valid_files(dest, expected, verify_hashes=verify_hashes):
        return False
    shard_bytes = sum((dest / shard).stat().st_size for shard in SHARDS)
    (dest / MARKER).write_text(
        json.dumps(
            {
                "repo": REPO,
                "revision": REVISION,
                "file_count": len(expected),
                "shard_bytes": shard_bytes,
            },
            sort_keys=True,
        )
        + "\n"
    )
    return True


def next_environment(attempt: int) -> dict[str, str] | None:
    if attempt >= 2:
        return None
    env = dict(os.environ)
    if attempt == 0:
        env["HF_ENDPOINT"] = "https://huggingface.co"
    else:
        env["HF_ENDPOINT"] = MIRROR
        for key in PROXY_KEYS:
            env.pop(key, None)
    env["_QWEN4_DL_ATTEMPT"] = str(attempt + 1)
    return env


def download(dest: Path, force_download: bool, expected: dict[str, dict], platform: str) -> int:
    from huggingface_hub import snapshot_download

    attempt = int(os.environ.get("_QWEN4_DL_ATTEMPT", "0"))
    print(
        f"[qwen4-heal] attempt={attempt + 1} repo={REPO} revision={REVISION} "
        f"endpoint={os.environ.get('HF_ENDPOINT', 'default')}",
        flush=True,
    )
    try:
        path = snapshot_download(
            repo_id=REPO,
            revision=REVISION,
            local_dir=str(dest),
            max_workers=8,
            force_download=force_download,
        )
    except Exception as exc:  # noqa: BLE001 - fall through to the next endpoint
        print(f"[qwen4-heal] attempt={attempt + 1} failed: {exc}", file=sys.stderr, flush=True)
        env = next_environment(attempt)
        if env is None:
            return 1
        # Replace the locked process instead of spawning a child that would
        # wait forever for the flock still held by this process.
        os.execve(
            sys.executable,
            [sys.executable, str(Path(__file__).resolve()), "--dest", str(dest), "--platform", platform],
            env,
        )
        return 1  # unreachable when execve succeeds

    # huggingface_hub 0.34 local_dir checks size but not every content digest;
    # hash the fetched snapshot before publishing the completion marker.
    if not validate_existing(Path(path), expected):
        print(f"[qwen4-heal] downloaded snapshot failed validation: {path}", file=sys.stderr)
        return 1
    print(f"[qwen4-heal] downloaded and validated to {path}", flush=True)
    return 0


def local_storage(storage: dict[str, str], platform: str) -> bool:
    if (
        storage["fstype"] not in {"ext4", "xfs"}
        or not storage["source"].startswith("/dev/")
        or "ro" in storage["options"]
    ):
        return False
    if platform == "thead":
        # Only the two dsw hosts whose /dev/vdp and /dev/vdr local model
        # disks were directly inspected are CI-writable. Other T-Head sources
        # stay refused until host storage is verified.
        return storage["source"].split("[", 1)[0] in {"/dev/vdp", "/dev/vdr"}
    return True


def run(dest: Path, lock_file, platform: str) -> int:
    print(f"[qwen4-heal] {fingerprint(dest)}", flush=True)
    storage = mount_for(dest)
    if not local_storage(storage, platform):
        print(
            f"[qwen4-heal] REFUSED storage is not a writable local /dev-backed filesystem: "
            f"{storage}; no data written",
            file=sys.stderr,
        )
        return 1

    expected = expected_files()
    if validate_existing(dest, expected):
        print(f"[qwen4-heal] {dest} already populated and hash-validated, skipping", flush=True)
        return 0

    dest.mkdir(parents=True, exist_ok=True)
    # If any prior payload exists but failed hash validation, force a clean
    # fetch rather than letting snapshot_download reuse a same-size bad file.
    force_download = any(dest.iterdir())
    existing = (
        0
        if force_download
        else sum(
            path.stat().st_blocks * 512
            for path in dest.rglob("*")
            if path.is_file()
            and (
                path.relative_to(dest).as_posix() in expected
                or ".cache" in path.parts
            )
        )
    )
    free = shutil.disk_usage(dest).free
    required = max(10 * GIB, 120 * GIB - existing)
    print(
        f"[qwen4-heal] existing_bytes={existing} free_gib={free / GIB:.1f} "
        f"required_gib={required / GIB:.1f}",
        flush=True,
    )
    if free < required:
        print(
            f"[qwen4-heal] REFUSED insufficient disk: need {required / GIB:.1f} GiB, "
            f"have {free / GIB:.1f} GiB",
            file=sys.stderr,
        )
        return 1
    return download(dest, force_download=force_download, expected=expected, platform=platform)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default="/data/models/Qwen/Qwen4-35B-A3B")
    parser.add_argument("--platform", required=True)
    args = parser.parse_args()
    dest = Path(args.dest)
    if dest.name != MODEL:
        parser.error(f"--dest must end in {MODEL}")
    # Refuse shared/read-only storage before creating even a lock file or
    # parent dir. Check the resolved destination too, in case it is a symlink
    # or nested bind mount with different storage.
    if dest.is_symlink():
        print(f"[qwen4-heal] REFUSED symlink destination: {dest}", file=sys.stderr)
        return 1
    for path in (dest.parent, dest):
        storage = mount_for(path)
        if not local_storage(storage, args.platform):
            print(f"[qwen4-heal] REFUSED storage before any write: {storage}", file=sys.stderr)
            return 1
    os.environ.setdefault("HF_ENDPOINT", MIRROR)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest.parent / ".qwen4-model-heal.lock", "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        return run(dest, lock_file, args.platform)


if __name__ == "__main__":
    raise SystemExit(main())
