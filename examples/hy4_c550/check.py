# SPDX-License-Identifier: Apache-2.0

"""Validate the quantized checkpoint and ensure imports resolve to the PR stack."""

import argparse
import hashlib
import importlib.metadata as meta
import importlib.util
import json
from pathlib import Path

VERSIONS = {
    "vllm": "0.24.0+empty",
    "torch": "2.10.0+metax3.8.2.2",
    "transformers": "5.15.0",
    "flagtree": "0.7.0+metax.git317a0249",
    "flag_gems": "5.5.0.dev0+g8200f71f5.d20261020",
}


def runtime():
    for key, expected in VERSIONS.items():
        found = meta.version(key)
        if found != expected:
            raise RuntimeError(f"{key} {found} != {expected}")
    for key, folder in (
        ("vllm_fl", Path(__file__).resolve().parents[2]),
        ("flaggems_vllm", Path("/opt/hy4-operators/src")),
        ("flagcx", Path("/opt/hy4-flagcx/src")),
    ):
        spec = importlib.util.find_spec(key)
        paths = list(spec.submodule_search_locations or []) if spec else []
        if not paths or Path(paths[0]).resolve() != (folder / key).resolve():
            raise RuntimeError(f"{key}: expected {folder / key}, got {paths}")
    for name, digest in (
        (
            "hy4_final_topk",
            "c75f3189e48137c0ee4f1a51caa1c95beaeb2e6e6167a2d7fcc3a875c2eb2e42",
        ),
        (
            "hy4_final_prefill",
            "c8cb2db6650496849ab38fdb41746eae232b2d6580dba3f55d6b5192039a9fda",
        ),
    ):
        provider = Path("/opt/hy4-operators/src") / f"{name}.py"
        spec = importlib.util.find_spec(name)
        if not spec or not spec.origin or Path(spec.origin).resolve() != provider:
            raise RuntimeError(f"Expected {name} at {provider}")
        if hashlib.sha256(provider.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Unexpected {name} digest")
    for group in ("vllm.platform_plugins", "vllm.general_plugins"):
        (ep,) = meta.entry_points(group=group, name="fl")
        if not ep.value.startswith("vllm_fl:"):
            raise RuntimeError(f"Unexpected plugin: {ep}")
    print("HY4 environment verified", flush=True)


def checkpoint(root, spec):
    for name, key in [
        ("config.json", "config_sha256"),
        ("model.safetensors.index.json", "index_sha256"),
    ]:
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != spec[key]:
            raise ValueError(f"Unexpected {name}. Use {spec['checkpoint']}.")
    files = set(
        json.loads((root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ].values()
    )
    if len(files) != spec["shards"] or any(
        Path(f).name != f or not (root / f).is_file() for f in files
    ):
        raise ValueError("Unexpected or missing HY4 weight shards")
    if sum((root / f).stat().st_size for f in files) != spec["shard_bytes"]:
        raise ValueError("Unexpected aggregate shard length")
    if not (root / "tokenizer.json").is_file():
        raise FileNotFoundError("Provide the checkpoint tokenizer")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime", action="store_true")
    p.add_argument("--model", type=Path)
    opts = p.parse_args()
    if not opts.runtime and not opts.model:
        p.error("Choose --runtime and/or --model")
    if opts.runtime:
        runtime()
    if opts.model:
        checkpoint(
            opts.model,
            json.loads(Path(__file__).with_name("checkpoint.json").read_text()),
        )
