# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Prepare a complete CosyVoice3 source and wheel staging area using public releases."""

import argparse
import hashlib
import json
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

ARCHIVES = {
    "CosyVoice": (
        "FunAudioLLM/CosyVoice",
        "074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc",
        "10c587f0853db27667a64a0a2dc0788b1c782cdab223682691db78702082a550",
    ),
    "CosyVoice/third_party/Matcha-TTS": (
        "shivammehta25/Matcha-TTS",
        "dd9105b34bf2be2230f4aa1e4769fb586a3c824e",
        "59c43afae79110e4057eaa43f45b5558b556435da8fc85eab83f0c819ba3358d",
    ),
}


def download(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def fetch(path, url, expected):
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        return
    data = download(url)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected digest for {path.name}")
    path.write_bytes(data)
    print(f"Verified {path.name}", flush=True)


def sources(dest):
    for folder, (repo, commit, expected) in ARCHIVES.items():
        project = repo.split("/")[1]
        path = dest / f"{project}.tar.gz"
        fetch(path, f"https://codeload.github.com/{repo}/tar.gz/{commit}", expected)
        with tarfile.open(path) as src:
            # Matcha-TTS contains a training data link to a machine-specific
            # absolute path. Keep only archive-local links validated by tarfile.
            src.extractall(
                dest,
                members=(
                    m for m in src if not (m.issym() and Path(m.linkname).is_absolute())
                ),
                filter="data",
            )
        target = dest / folder
        if target.exists():
            target.rmdir()  # GitHub archives may contain an empty submodule directory.
        (dest / f"{project}-{commit}").rename(target)


def packages(dest, requirements):
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename

    ranks = {t: i for i, t in enumerate(sys_tags())}

    def package(row):
        name, version = row.split("==")
        entries = json.loads(download(f"https://pypi.org/pypi/{name}/{version}/json"))[
            "urls"
        ]
        options = []
        for item in entries:
            if item["yanked"]:
                continue
            filename = item["filename"]
            if item["packagetype"] == "sdist":
                options.append((len(ranks), filename, item))
            elif filename.endswith(".whl"):
                compatible = [
                    ranks[t] for t in parse_wheel_filename(filename)[3] if t in ranks
                ]
                if compatible:
                    options.append((min(compatible), filename, item))
        if not options:
            raise ValueError("Missing distribution for " + row)
        _, filename, item = min(options)
        url = item["url"]
        if (
            Path(filename).name != filename
            or urlparse(url).hostname != "files.pythonhosted.org"
            or not url.startswith("https://")
        ):
            raise ValueError("Unexpected package location")
        # The expected content hash always comes from PyPI, including when
        # using the public Tsinghua mirror for downloads on C550 hosts.
        expected = item["digests"]["sha256"]
        mirror = url.replace("files.pythonhosted.org", "pypi.tuna.tsinghua.edu.cn", 1)
        try:
            fetch(dest / filename, mirror, expected)
        except OSError:
            fetch(dest / filename, url, expected)

    dest.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(package, requirements))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--lock", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.lock:
        packages(
            args.directory / "downloads",
            [
                s
                for s in args.lock.read_text().splitlines()
                if s and not s.startswith("#")
            ],
        )
    sources(args.directory)
