# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Start one node of a four-node C550 DeepSeek-V4-Pro W8A8 service."""

from __future__ import annotations

import argparse
import json
import os
import shlex
from importlib import metadata
from pathlib import Path

CONTEXTS = {"short": 8192, "mid": 17408, "long": 66560}
ARCHITECTURE = "DeepseekV4ProFLForCausalLM"
PLUGIN = "fl_deepseek_v4_pro"


def check_checkpoint(model: Path) -> None:
    config = json.loads((model / "config.json").read_text())
    if "DeepseekV4ForCausalLM" not in config.get("architectures", []):
        raise ValueError("Expected a DeepseekV4ForCausalLM checkpoint")
    if config.get("num_hidden_layers") != 61 or config.get("hidden_size") != 7168:
        raise ValueError("Expected the 61-layer DeepSeek-V4-Pro checkpoint")

    # The MetaX W8A8 export stores its groups in compression_config.
    # Read the same JSON metadata as vLLM. Training YAML can have Python tags.
    quant = config.get("quantization_config") or config.get("compression_config") or {}
    groups = quant.get("config_groups") or {}
    if quant.get("quant_method") != "compressed-tensors" or not groups:
        raise ValueError("Expected compressed-tensors quantization groups")
    for name, group in groups.items():
        for key in ("weights", "input_activations"):
            scheme = group.get(key) or {}
            if scheme.get("num_bits") != 8 or scheme.get("type") != "int":
                raise ValueError(f"Expected INT8 {key} in quantization group {name}")

    index = json.loads((model / "model.safetensors.index.json").read_text())
    shards = set(index.get("weight_map", {}).values())
    if not shards:
        raise ValueError("Empty safetensors weight map")
    for name in sorted(shards | {"tokenizer.json"}):
        path = model / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty checkpoint file: {path}")


def check_runtime() -> None:
    if metadata.version("vllm").split("+")[0] != "0.28.0":
        raise ValueError("Install the MetaX build of vLLM 0.28.0")
    for group, name in (("platform", "metax"), ("general", PLUGIN)):
        entries = metadata.entry_points(group=f"vllm.{group}_plugins", name=name)
        if not entries:
            raise ValueError(
                f"Missing {group} plugin {name}. Check the image and install this checkout"
            )


def selected_plugins() -> str:
    """Keep MetaX's own model and out-of-tree kernel registrations."""
    entries = metadata.entry_points()
    group = "vllm.general_plugins"
    plugins = (
        entries.select(group=group)
        if hasattr(entries, "select")
        else entries.get(group, ())
    )
    native = sorted(
        ep.name
        for ep in plugins
        if ep.value.split(":")[0].split(".")[0] == "vllm_metax"
    )
    return ",".join(dict.fromkeys(["metax", PLUGIN, *native]))


def launch_plan(args: argparse.Namespace) -> tuple[dict[str, str], list[str]]:
    env = {
        "GEMS_VENDOR": "metax",
        "VLLM_PLUGINS": selected_plugins(),
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        "VLLM_HOST_IP": args.node_ip,
        "VLLM_ENGINE_READY_TIMEOUT_S": "7200",
        "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": "3600",
    }
    if args.interface:
        for library in ("GLOO", "MCCL", "NCCL"):
            env[f"{library}_SOCKET_IFNAME"] = args.interface

    options = {
        "served-model-name": "deepseek-v4-pro",
        "hf-overrides": json.dumps({"architectures": [ARCHITECTURE]}),
        "tokenizer-mode": "deepseek_v4",
        "host": args.host,
        "port": args.port,
        "master-addr": args.master_addr,
        "master-port": args.master_port,
        "distributed-executor-backend": "mp",
        "nnodes": 4,
        "node-rank": args.node_rank,
        "tensor-parallel-size": 8,
        "pipeline-parallel-size": 4,
        "dtype": "bfloat16",
        "kv-cache-dtype": "bfloat16",
        "block-size": 256,
        "max-model-len": CONTEXTS[args.profile],
        "gpu-memory-utilization": 0.88,
        "max-num-seqs": args.max_num_seqs,
        "max-num-batched-tokens": 1024,
        # Keep the vendor sparse attention path in single-token query mode.
        "long-prefill-token-threshold": 1,
    }
    if args.profile == "long":
        options["kv-cache-memory-bytes"] = 4 * 1024**3

    argv = ["vllm", "serve", str(args.model)]
    for key, value in options.items():
        argv.extend([f"--{key}", str(value)])
    argv.extend(
        [
            "--disable-custom-all-reduce",
            "--no-enable-prefix-caching",
            "--enable-chunked-prefill",
            "--no-enable-flashinfer-autotune",
            "--no-async-scheduling",
            "--enforce-eager",
        ]
    )
    if args.node_rank:
        argv.append("--headless")
    if args.trust_remote_code:
        argv.append("--trust-remote-code")
    return env, argv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--node-rank", type=int, choices=range(4), required=True)
    parser.add_argument("--node-ip", required=True)
    parser.add_argument("--master-addr", required=True)
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--interface", help="Local socket interface for Gloo and MCCL")
    parser.add_argument(
        "--host", default="localhost", help="HTTP bind address on rank 0"
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--profile", choices=CONTEXTS, default="short")
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print a plan without accessing weights or accelerators",
    )
    args = parser.parse_args()
    if not 1 <= args.max_num_seqs <= 64:
        parser.error("--max-num-seqs must be in [1, 64]")
    if (
        not 0 < args.master_port <= 65535
        or not 0 < args.port <= 65535
        or args.master_port == args.port
    ):
        parser.error("Choose distinct HTTP and master ports in [1, 65535]")
    if not args.node_ip.strip() or not args.master_addr.strip():
        parser.error("Both the local address and the rendezvous address are required")

    env, argv = launch_plan(args)
    if args.dry_run:
        print(shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *argv]))
        return

    try:
        check_checkpoint(args.model)
        check_runtime()
    except (ValueError, OSError, metadata.PackageNotFoundError) as error:
        parser.error(str(error))
    os.execvpe(argv[0], argv, {**os.environ, **env})


if __name__ == "__main__":
    main()
