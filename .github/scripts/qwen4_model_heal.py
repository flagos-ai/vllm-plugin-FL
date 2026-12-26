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
import subprocess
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
            if (
                target == mountpoint or target.startswith(mountpoint.rstrip("/") + "/")
            ) and (best is None or len(mountpoint) > best[0]):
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
            details.append(
                f"{path}:dev={stat.st_dev}:ino={stat.st_ino}:mtime={stat.st_mtime_ns}"
            )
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
            print(
                f"[qwen4-heal] manifest endpoint={endpoint} files={len(files)}",
                flush=True,
            )
            return files
        except Exception as exc:  # noqa: BLE001 - try the next metadata endpoint
            last_error = exc
            print(
                f"[qwen4-heal] manifest endpoint={endpoint} failed: {exc}",
                file=sys.stderr,
            )
    raise RuntimeError(f"Could not fetch the pinned model manifest: {last_error}")


def file_digest(path: Path, algorithm: str, size: int) -> str:
    digest = hashlib.sha1() if algorithm == "git-sha1" else hashlib.sha256()
    if algorithm == "git-sha1":
        digest.update(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def valid_file(
    path: Path, name: str, metadata: dict, verify_hashes: bool = True
) -> bool:
    try:
        if path.is_symlink():
            return False
        stat = path.stat()
        if not path.is_file() or stat.st_size != metadata["size"]:
            return False
        if name in SHARDS and stat.st_blocks * 512 < metadata["size"]:
            return False
        return not (
            verify_hashes
            and file_digest(path, metadata["algorithm"], stat.st_size)
            != metadata["digest"]
        )
    except OSError:
        return False


def valid_files(
    dest: Path, expected: dict[str, dict], verify_hashes: bool = True
) -> bool:
    if not (dest / "config.json").is_file():
        return False
    try:
        config = json.loads((dest / "config.json").read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict) or config.get("model_type") != "qwen4_moe":
        return False
    return all(
        valid_file(dest / name, name, metadata, verify_hashes=verify_hashes)
        for name, metadata in expected.items()
    )


def assert_mutation_safe(dest: Path) -> None:
    """Reject symlinked directories and nested mounts before mutating payloads."""
    resolved = str(dest.resolve())
    with open("/proc/self/mountinfo") as stream:
        for line in stream:
            left = line.rstrip("\n").split(" - ", 1)[0]
            mountpoint = unescape_mount(left.split()[4])
            if mountpoint != resolved and mountpoint.startswith(
                resolved.rstrip("/") + "/"
            ):
                raise RuntimeError(
                    f"Refusing nested mount below model destination: {mountpoint}"
                )
    for path in dest.rglob("*"):
        if path.is_symlink() and path.is_dir():
            raise RuntimeError(
                f"Refusing symlinked directory below model destination: {path}"
            )


def prune_invalid(dest: Path, expected: dict[str, dict]) -> tuple[list[str], int]:
    """Remove invalid payload files and return reusable local/cache bytes.

    Hugging Face resumes ``.cache`` partials, but a same-size corrupt payload
    must be removed before snapshot_download can reuse it. Valid payload files
    stay in place so a six-hour cancellation can be continued by the next run.
    """
    assert_mutation_safe(dest)
    removed = []
    reusable = 0
    for name, metadata in expected.items():
        path = dest / name
        if valid_file(path, name, metadata):
            reusable += metadata["size"]
            continue
        removed.append(name)
        if path.is_symlink() or path.exists():
            if path.is_dir() and not path.is_symlink():
                raise RuntimeError(f"Expected file is a directory: {path}")
            path.unlink()
    marker = dest / MARKER
    if marker.is_symlink() or marker.exists():
        marker.unlink()
    for path in dest.rglob("*.incomplete"):
        if path.is_file():
            reusable += path.stat().st_blocks * 512
    print(
        f"[qwen4-heal] invalid_files={len(removed)} reusable_gib={reusable / GIB:.1f}",
        flush=True,
    )
    return removed, reusable


def remove_incomplete_cache(dest: Path) -> None:
    assert_mutation_safe(dest)
    removed = 0
    for path in dest.rglob("*.incomplete"):
        if path.is_file() or path.is_symlink():
            path.unlink()
            removed += 1
    print(f"[qwen4-heal] removed_incomplete_cache={removed}", flush=True)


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
    marker = dest / MARKER
    if marker.is_symlink() or (marker.exists() and not marker.is_file()):
        raise RuntimeError(f"Refusing unsafe completion marker path: {marker}")
    shard_bytes = sum((dest / shard).stat().st_size for shard in SHARDS)
    marker.write_text(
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


def download(dest: Path, expected: dict[str, dict], platform: str, lock_file) -> int:
    from huggingface_hub import snapshot_download

    attempt = int(os.environ.get("_QWEN4_DL_ATTEMPT", "0"))
    print(
        f"[qwen4-heal] attempt={attempt + 1} repo={REPO} revision={REVISION} "
        f"endpoint={os.environ.get('HF_ENDPOINT', 'default')}",
        flush=True,
    )
    for repair_round in range(2):
        try:
            path = snapshot_download(
                repo_id=REPO,
                revision=REVISION,
                local_dir=str(dest),
                max_workers=8,
                force_download=False,
            )
        except Exception as exc:  # noqa: BLE001 - fall through to the next endpoint
            print(
                f"[qwen4-heal] attempt={attempt + 1} failed: {exc}",
                file=sys.stderr,
                flush=True,
            )
            env = next_environment(attempt)
            if env is None:
                return 1
            # Keep the original flock alive in the parent and pass the locked
            # descriptor to the fallback child so it never reacquires its own
            # lock. This avoids both the execve inheritance gap and self-deadlock.
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--dest",
                    str(dest),
                    "--platform",
                    platform,
                    "--lock-fd",
                    str(lock_file.fileno()),
                ],
                env=env,
                pass_fds=(lock_file.fileno(),),
                check=False,
            )
            return result.returncode

        # huggingface_hub 0.34 local_dir checks size but not every content digest;
        # hash the fetched snapshot before publishing the completion marker.
        if validate_existing(Path(path), expected):
            print(f"[qwen4-heal] downloaded and validated to {path}", flush=True)
            return 0
        remove_incomplete_cache(Path(path))
        invalid, existing = prune_invalid(Path(path), expected)
        print(
            f"[qwen4-heal] downloaded snapshot failed validation: {path}; "
            f"invalid_files={len(invalid)} repair_round={repair_round + 1}",
            file=sys.stderr,
        )
        if not invalid or repair_round == 1:
            return 1
        if not ensure_disk(Path(path), existing):
            return 1
    return 1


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


def ensure_disk(dest: Path, existing: int) -> bool:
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
        return False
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
        print(
            f"[qwen4-heal] {dest} already populated and hash-validated, skipping",
            flush=True,
        )
        return 0

    dest.mkdir(parents=True, exist_ok=True)
    # Keep valid payload files and Hugging Face partials so a cancelled run can
    # resume. Same-size corrupt files are removed before snapshot_download.
    _, existing = prune_invalid(dest, expected)
    if not ensure_disk(dest, existing):
        return 1
    return download(dest, expected=expected, platform=platform, lock_file=lock_file)


def audit_unsafe_storage(dest: Path) -> int:
    """Read-only coverage check for shared or explicitly read-only storage."""
    print(f"[qwen4-heal] {fingerprint(dest)}", flush=True)
    if not dest.is_dir():
        print(f"[qwen4-heal] AUDIT MISSING {dest}", flush=True)
        return 1
    try:
        expected = expected_files()
    except Exception as exc:  # noqa: BLE001 - report an inconclusive audit
        print(f"[qwen4-heal] AUDIT UNKNOWN {dest}: {exc}", file=sys.stderr)
        return 1
    if valid_files(dest, expected):
        print(f"[qwen4-heal] AUDIT PRESENT {dest}", flush=True)
        return 0
    print(f"[qwen4-heal] AUDIT INVALID {dest}", flush=True)
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default="/data/models/Qwen/Qwen4-35B-A3B")
    parser.add_argument("--platform", required=True)
    parser.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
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
    os.environ.setdefault("HF_ENDPOINT", MIRROR)
    if args.lock_fd is not None:
        with os.fdopen(args.lock_fd, "a") as lock_file:
            return run(dest, lock_file, args.platform)
    unsafe_storage = None
    for path in (dest.parent, dest):
        storage = mount_for(path)
        if not local_storage(storage, args.platform):
            unsafe_storage = storage
            break
    if unsafe_storage is not None:
        print(
            f"[qwen4-heal] REFUSED storage before any write: {unsafe_storage}",
            file=sys.stderr,
        )
        return audit_unsafe_storage(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest.parent / ".qwen4-model-heal.lock", "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        return run(dest, lock_file, args.platform)


if __name__ == "__main__":
    raise SystemExit(main())
