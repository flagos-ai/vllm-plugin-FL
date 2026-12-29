# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Rebuild the 0.28 layer in an isolated public C550 image; no GPU is needed."""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from http.client import IncompleteRead
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

RELEASES = Path(__file__).with_name("public-releases.txt")
ALLOWED = {"repos.metax-tech.com", "files.pythonhosted.org", "codeload.github.com"}


def pins():
    result = {}
    for line in RELEASES.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        url, digest = line.split("#sha256=")
        parsed = urlsplit(url)
        name = Path(parsed.path).name
        if parsed.netloc == "codeload.github.com":
            source = re.fullmatch(
                r"/flagos-ai/(FlagGems(?:-vllm)?)/tar\.gz/([0-9a-f]{40})", parsed.path
            )
            if not source:
                raise ValueError("Unexpected operator repository")
            name = f"{source[1]}-{source[2]}.tar.gz"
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


def download(url, path):
    # Preserve verified server byte offsets on a slow PyPI connection. A server
    # that ignores Range must return a complete response before any install.
    with path.open("xb") as dst:
        for attempt in range(6):
            pos = dst.tell()
            request = Request(url)
            if pos:
                request.add_header("Range", f"bytes={pos}-")
            try:
                with urlopen(request, timeout=45) as src:
                    if src.status == 206:
                        if not src.headers.get("Content-Range", "").startswith(
                            f"bytes {pos}-"
                        ):
                            raise ValueError("Unexpected partial response")
                    elif src.status == 200:
                        if pos:
                            dst.seek(0)
                            dst.truncate()
                            pos = 0
                    else:
                        raise ValueError("Unexpected release response")
                    size = src.headers.get("Content-Length")
                    shutil.copyfileobj(src, dst, 64 * 1024)
                    if size is not None and dst.tell() - pos != int(size):
                        raise OSError("Incomplete release download")
                    return
            except (OSError, IncompleteRead):
                if attempt == 5:
                    raise
                time.sleep(2)


def public_url(url):
    # The optional TUNA mirror only transports the exact PyPI artifacts.
    # Both hosts must match the same release lock before installation.
    choice = os.environ.get("K7B_PYPI", "pypi")
    if choice not in ("pypi", "tuna"):
        raise ValueError("K7B_PYPI must be pypi or tuna")
    if choice == "tuna" and urlsplit(url).netloc == "files.pythonhosted.org":
        return url.replace(
            "https://files.pythonhosted.org/", "https://pypi.tuna.tsinghua.edu.cn/", 1
        )
    return url


# The upstream server replaced this wheel at the same URL and version.
# Only an existing offline set may contain the previous exact build.
TVM_URL = (
    "https://repos.metax-tech.com/r/maca-pypi/packages/apache-tvm-ffi/0.1.11+maca/"
    "apache_tvm_ffi-0.1.11+maca-cp312-abi3-linux_x86_64.whl"
)
TVM_CURRENT = "66be74e7c885e7827b4a4558c5ff792dfab5c279fdfec690d1fc26e6f70a7ebb"
TVM_PREVIOUS = "6c72705957e889a66966dc428e12ece6e60582820adf91a3db25a6604c7542e4"


def stage(directory, offline=False):
    releases = pins()

    def get(name):
        url, expected = releases[name]
        path = directory / name
        if not offline and not path.exists():
            download(public_url(url), path)
        with path.open("rb") as src:
            actual = file_digest(src, "sha256").hexdigest()
        previous = (
            offline
            and url == TVM_URL
            and expected == TVM_CURRENT
            and actual == TVM_PREVIOUS
        )
        if actual != expected and not previous:
            raise ValueError(f"Digest mismatch: {name}")
        print("Checked", name, actual, flush=True)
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
    (source,) = [path for path in packages if path.name == "vllm-0.28.0.tar.gz"]
    projects = [path for path in packages if path.name.startswith("FlagGems")]
    if len(projects) != 2:
        raise ValueError("Expected both operator source archives")
    subprocess.run(
        [
            *pip,
            "uninstall",
            "-y",
            "vllm-plugin-fl",
            "vllm-metax",
            "vllm",
            "flag-gems",
            "flaggems-vllm",
        ],
        check=True,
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
    # codeload leaves out .git, so supply the SCM version of the pinned commit.
    root = Path("/opt/k7b-src")
    root.mkdir()
    for archive in projects:
        folder = archive.name.removesuffix(".tar.gz")
        project, _ = folder.rsplit("-", 1)
        with tarfile.open(archive) as src:
            src.extractall(root, filter="data")
        target = root / project
        (root / folder).rename(target)
        build = os.environ.copy()
        if project == "FlagGems":
            build["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_FLAG_GEMS"] = (
                "5.5.0.dev0+gc2b27429b"
            )
        subprocess.run([*pip, *opts, "-e", str(target)], check=True, env=build)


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
