# SPDX-License-Identifier: Apache-2.0
"""Reproduce a GLM profile on top of the specified plugin revision in a new directory."""

import argparse
import hashlib
import shutil
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "4d4645b33627f0859e4b2d0be319bedc4562932d"
DIGEST = "199d2032387773655318966279d590d697b4f82dec5c0ddad92d508185dba03d"


def normalize(text):
    if not text.strip():
        return ""
    return "\n".join(x.rstrip() for x in text.rstrip().splitlines()) + "\n"


def assemble(archive, output, profile, role):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("unexpected plugin archive")
    if profile not in ("short", "mid", "long") or role not in ("p0", "p1", "d0", "d1"):
        raise ValueError("unknown profile or role")
    output.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive) as src:
        src.extractall(path=output, filter="data")
    plugin = output / ("vllm-plugin-FL-" + BASE)
    package = plugin / "vllm_fl"
    for path in package.rglob("*"):
        if path.is_file() and path.suffix in (".py", ".yaml", ".json"):
            path.write_text(
                normalize(path.read_text(encoding="utf-8")), encoding="utf-8"
            )
    shutil.copytree(HERE / "overlay" / "vllm_fl", package, dirs_exist_ok=True)
    group = "prefill" if role.startswith("p") else "decode"
    layers = ["common", "long" if profile == "long" else group]
    if profile == "mid":
        layers.append("mid-" + group)
    for layer in layers:
        patch = HERE / "patches" / ("glm52-" + layer + ".patch")
        subprocess.run(
            ["git", "apply", "--no-index", "--whitespace=error", str(patch)],
            cwd=plugin,
            check=True,
        )
    if profile == "long":
        shutil.copyfile(
            HERE / "profiles/long/glm52_aten_patch.py",
            package / "glm52/glm52_aten_patch.py",
        )
    return plugin


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("profile", choices=("short", "mid", "long"))
    parser.add_argument("role", choices=("p0", "p1", "d0", "d1"))
    args = parser.parse_args()
    print(assemble(args.archive, args.directory, args.profile, args.role))
