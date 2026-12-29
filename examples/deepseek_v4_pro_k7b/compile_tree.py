# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Build an optional MetaX FlagTree wheel using only the public base's LLVM."""

import os
import subprocess
import sys
import tarfile
from hashlib import file_digest
from pathlib import Path

from install_public import download, public_url

TREE = "3e4e3e1ff3851681bec214df9094cea8d08cf006"
TREE_SHA = "fd556c474b4d0bedd988c38b9de0a91173d694c4e72153b131ee3914ad41b348"
PLUGIN_SHA = "5e88a8bee5ade9caabda73170f3a1db0d899d2bd674be2d6a2756c6cbdd3e0f8"
PYBIND_SHA = "aa8f0aa6e0a94d3b64adfc38f560f33f15e589be2175e103c0a33c6bce55ee89"
PYBIND = "https://files.pythonhosted.org/packages/cd/8a/37362fc2b949d5f733a8b0f2ff51ba423914cabefe69f1d1b6aab710f5fe/pybind11-3.0.1-py3-none-any.whl"


def verify(path, sha):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != sha:
            raise ValueError(f"Unexpected compiler input {path.name}")
    print("Verified", path.name, flush=True)


def main():
    if not 1 <= int(os.environ["MAX_JOBS"]) <= 32:
        raise ValueError("Choose a compiler parallelism between 1 and 32")
    root = Path("/opt/k7b-tree-build")
    if root != Path.cwd():
        raise RuntimeError("Run inside Dockerfile.tree")
    plugin = Path(os.environ["LLVM_SYSPATH"]).parent / "metaxTritonPlugin.so"
    verify(plugin, PLUGIN_SHA)
    wheel = root / PYBIND.split("/")[-1]
    download(public_url(PYBIND), wheel)
    verify(wheel, PYBIND_SHA)
    archive = root / "FlagTree.tar.gz"
    download(f"https://codeload.github.com/flagos-ai/FlagTree/tar.gz/{TREE}", archive)
    verify(archive, TREE_SHA)
    with tarfile.open(archive) as src:
        src.extractall(root, filter="data")
    pip = [sys.executable, "-m", "pip"]
    subprocess.run([*pip, "install", "--no-deps", str(wheel)], check=True)
    output = Path("/opt/k7b-wheels")
    subprocess.run(
        [
            *pip,
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "-v",
            ".",
            "-w",
            str(output),
        ],
        cwd=root / f"FlagTree-{TREE}",
        check=True,
    )
    if len(list(output.glob("flagtree-0.7.0+metax-*.whl"))) != 1:
        raise ValueError("Unexpected FlagTree wheel identity")


if __name__ == "__main__":
    main()
