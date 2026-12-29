# SPDX-License-Identifier: Apache-2.0
"""Prepare only the HY4 C550 non-TLE selectors for variable batches."""

import ast
import hashlib
import sys
from pathlib import Path

PINS = {
    "decode": (
        "a6f7666758a90a71c2109223826e7580555680d8123e76fbff3ab685516b932f",
        "c75f3189e48137c0ee4f1a51caa1c95beaeb2e6e6167a2d7fcc3a875c2eb2e42",
    ),
    "prefill": (
        "a5065ab1a58a3bd803c3129d6a79d4ee7b8743f6d8b738ae32064d077dc17a03",
        "c8cb2db6650496849ab38fdb41746eae232b2d6580dba3f55d6b5192039a9fda",
    ),
}


def stabilize(stage: str, source: bytes) -> bytes:
    tree = ast.parse(source)
    (kernel,) = (
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == f"non_tle_top_k_per_row_{stage}"
    )
    # Keep the launch grid and scratch shapes tied to the real row count.
    # Only a redundant constexpr used for tuning on another backend is fixed.
    if any(isinstance(n, ast.Name) and n.id == "NUM_ROWS" for n in ast.walk(kernel)):
        raise ValueError("The kernel now uses NUM_ROWS")
    if source.count(b"NUM_ROWS=num_rows,") != 1:
        raise ValueError("Unexpected TopK launch signature")
    return source.replace(b"NUM_ROWS=num_rows,", b"NUM_ROWS=0,")


def prepare(stage: str, src: Path, dst: Path) -> None:
    original, prepared = PINS[stage]
    data = src.read_bytes()
    if hashlib.sha256(data).hexdigest() != original:
        raise ValueError("Unexpected TopK source")
    result = stabilize(stage, data)
    if hashlib.sha256(result).hexdigest() != prepared:
        raise ValueError("Unexpected prepared TopK selector")
    with dst.open("xb") as handle:
        handle.write(result)


if __name__ == "__main__":
    prepare(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
