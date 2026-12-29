# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Rebuild the 0.28 layer in an isolated public C550 image; no GPU is needed."""

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import urlopen

RELEASES = Path(__file__).with_name("public-releases.txt")
ALLOWED = {"repos.metax-tech.com", "files.pythonhosted.org"}


def pins():
    result = {}
    for line in RELEASES.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        url, digest = line.split("#sha256=")
        parsed = urlsplit(url)
        name = Path(parsed.path).name
        if (
            parsed.scheme != "https"
            or parsed.netloc not in ALLOWED
            or parsed.query
            or parsed.fragment
            or not re.fullmatch("[a-f0-9]{64}", digest)
            or not re.fullmatch(r"[a-zA-Z0-9_.+-]+\.(whl|tar\.gz)", name)
            or name in result
        ):
            raise ValueError("Invalid release pin")
        result[name] = (url, digest)
    return result


def stage(directory, offline=False):
    releases = pins()

    def get(name):
        url, expected = releases[name]
        path = directory / name
        if not offline and not path.exists():
            for attempt in range(3):
                try:
                    with urlopen(url, timeout=120) as src, path.open("xb") as dst:
                        shutil.copyfileobj(src, dst, 1024 * 1024)
                    break
                except FileExistsError:
                    raise
                except OSError:
                    path.unlink(missing_ok=True)
                    if attempt == 2:
                        raise
                    time.sleep(3)
        with path.open("rb") as src:
            if file_digest(src, "sha256").hexdigest() != expected:
                raise ValueError(f"Digest mismatch: {name}")
        print("Checked", name, flush=True)
        return path

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(get, releases))


def install(packages):
    # Modify only the public Docker build layer, never the host interpreter.
    if (
        Path(sys.prefix) != Path("/opt/conda")
        or os.environ.get("K7B_IMAGE_BUILD") != "1"
    ):
        raise RuntimeError("Use Dockerfile.public inside the public C550 base")
    if metadata.version("torch") != "2.10.0+metax3.8.2.2":
        raise RuntimeError("Unexpected native PyTorch")
    pip = [sys.executable, "-m", "pip", "--disable-pip-version-check", "--no-cache-dir"]
    opts = ["install", "--no-deps", "--no-index", "--no-build-isolation"]
    wheels = [str(path) for path in packages if path.suffix == ".whl"]
    (source,) = [path for path in packages if path.suffix == ".gz"]
    subprocess.run(
        [*pip, "uninstall", "-y", "vllm-plugin-fl", "vllm-metax", "vllm"], check=True
    )
    subprocess.run([*pip, *opts, *wheels], check=True)
    # Build only upstream Python sources, using the separate MetaX plugin
    # for all device-specific operators and platform integration.
    env = dict(
        os.environ,
        VLLM_TARGET_DEVICE="empty",
        VLLM_VERSION_OVERRIDE="0.28.0",
        CARGO_NET_OFFLINE="true",
    )
    subprocess.run([*pip, *opts, str(source)], check=True, env=env)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--download-only", type=Path, help="Stage a new directory of verified packages"
    )
    mode.add_argument(
        "--offline", type=Path, help="Install from a previously populated directory"
    )
    args = p.parse_args()
    if args.download_only:
        args.download_only.mkdir(mode=0o700)
        stage(args.download_only)
    elif args.offline:
        install(stage(args.offline, offline=True))
    else:
        with TemporaryDirectory() as tmp:
            install(stage(Path(tmp)))


if __name__ == "__main__":
    main()
