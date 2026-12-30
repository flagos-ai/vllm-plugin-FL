# SPDX-License-Identifier: Apache-2.0
"""Check the reference W8A8 metadata and optionally hash every shard."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MANIFEST = Path(__file__).with_name("checkpoint.json")


def verify(root, full=False):
    files = json.loads(MANIFEST.read_bytes())
    shards = {name for name in files if name.endswith(".safetensors")}
    size = sum(files[name][0] for name in shards)
    if len(files) != 289 or len(shards) != 282 or size != 756265977024:
        raise ValueError("Invalid checkpoint manifest")

    def check(name):
        path = root / name
        if Path(name).name != name or path.stat().st_size != files[name][0]:
            raise ValueError(f"Wrong file size: {name}")
        if full or name not in shards:
            with path.open("rb") as fp:
                sha = hashlib.sha256()
                for buf in iter(lambda: fp.read(8 * 1024 * 1024), b""):
                    sha.update(buf)
            if sha.hexdigest() != files[name][1]:
                raise ValueError(f"Wrong SHA-256: {name}")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(check, files))
    index = json.loads((root / "model.safetensors.index.json").read_bytes())
    if set(index["weight_map"].values()) != shards:
        raise ValueError("Weight index differs from the reference layout")
    mode = (
        "289 files hashed" if full else "7 metadata files hashed, shard sizes checked"
    )
    print(f"{mode}. Found {len(shards)} indexed shards, {size} bytes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--full", action="store_true", help="Read and hash all 756 GB")
    args = parser.parse_args()
    verify(args.weights, args.full)
