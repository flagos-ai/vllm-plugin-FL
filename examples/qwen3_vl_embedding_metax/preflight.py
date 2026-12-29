# SPDX-License-Identifier: Apache-2.0
"""Validate the archived E1 checkpoint and record the effective runtime."""

import hashlib
import json
import os
from importlib import metadata
from pathlib import Path

EXPECTED = {
    "config.json": "1eaa88d8d8824a47304e864c14101fe9efe3286607a7573f27eb723637f0d73d",
    "model.safetensors.index.json": "f8656aa4a0a666568f6f6befe980a2ba02d9702eb909bd4c211d6f5db1f980ea",
}


def check_torch(actual):
    # Compare the full vendor build. Plain 2.10.0 is insufficient.
    expected = os.environ.get("E1_TORCH_VERSION", "2.10.0+metax3.9.0.8")
    if expected not in ("2.10.0+metax3.9.0.8", "2.10.0+metax3.8.1.0"):
        raise RuntimeError(f"Unsupported E1_TORCH_VERSION: {expected}")
    if actual != expected:
        raise RuntimeError(
            f"Expected torch {expected}, found {actual}. "
            "Use the C550 image pinned in container.sh. "
            "Set E1_TORCH_VERSION=2.10.0+metax3.8.1.0 only for the comparison image."
        )


def checkpoint(model):
    for name, expected in EXPECTED.items():
        if hashlib.sha256((model / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"E1 checkpoint mismatch: {name}")
    index = json.loads((model / "model.safetensors.index.json").read_bytes())
    names = sorted(set(index["weight_map"].values()))
    if not names or not all((model / name).is_file() for name in names):
        raise ValueError("Incomplete checkpoint")
    return names


def fl():
    import vllm_fl

    plugin = Path(vllm_fl.__file__).resolve()
    site = Path(os.environ.get("E1_SITE", "/plugin")).resolve()
    if plugin != site / "vllm_fl/__init__.py":
        raise RuntimeError(f"Wrong plugin source: {plugin}")
    if "E1_SITE" in os.environ:
        for package in ("vllm-plugin-fl", "transformers"):
            root = Path(metadata.distribution(package).locate_file("")).resolve()
            if root != site:
                raise RuntimeError(f"Incorrect {package} distribution: {root}")
    for group, func in (
        ("vllm.platform_plugins", "register"),
        ("vllm.general_plugins", "register_model"),
    ):
        entries = [e for e in metadata.entry_points(group=group) if e.name == "fl"]
        if len(entries) != 1 or entries[0].load() is not getattr(vllm_fl, func):
            raise RuntimeError(f"Invalid plugin entry point: {group}")
    return plugin


def main():
    import torch

    native = os.environ.get("E1_PRESET") == "native"
    if native:
        if not metadata.version("vllm-metax").startswith("0.32.0+g0962c87."):
            raise RuntimeError("Build Dockerfile.native for the reference profiler")
        plugin = "vllm_metax"
        extra = ("vllm-metax", "triton")
    else:
        plugin = fl()
        extra = ("flag-gems", "flaggems-vllm", "flagtree")
    if torch.cuda.device_count() != 1 or "C550" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected a single visible C550")
    versions = {
        p: metadata.version(p)
        for p in (
            "torch",
            "vllm",
            "transformers",
            *extra,
            "numpy",
        )
    }
    if not native:
        check_torch(versions["torch"])
    if versions["vllm"] != "0.32.0+empty" or versions["transformers"] != "5.19.0":
        raise RuntimeError(f"Unexpected runtime: {versions}")
    print(
        json.dumps(
            dict(
                plugin=str(plugin), versions=versions, shards=checkpoint(Path("/model"))
            )
        )
    )


if __name__ == "__main__":
    main()
