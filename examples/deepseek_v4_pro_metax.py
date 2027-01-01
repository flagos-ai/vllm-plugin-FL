# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Start one node of a four-node C550 DeepSeek-V4-Pro W8A8 service."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import sys
from importlib import metadata
from pathlib import Path

CONTEXTS = {"short": 8192, "mid": 17408, "long": 66560}
ARCHITECTURE = "DeepseekV4ProFLForCausalLM"
PLUGIN = "fl_deepseek_v4_pro"


def verify_k7b_checkpoint(model: Path) -> None:
    """Guard against similarly named W8A8 exports and a changed tokenizer."""
    digests = {
        "config.json": "10cd3e0fbcc9e9d6c78a0797df280d71ab49f2d531f4578e0a7f115c5ae9a4ec",
        "model.safetensors.index.json": "3f1a3f69a08c26b80111edf11714119a9aa284e21cc632518e8f2731e5c3518e",
        "tokenizer.json": "8421075aceec0741baf15179b6c337f443f9029e53ea88d8c1e909dd0d69b70b",
    }
    for name, expected in digests.items():
        if hashlib.sha256((model / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Wrong revision of DeepSeek-V4-Pro-0813-W8A8: {name}")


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
    if args.mode == "k7b":
        # Static PP headers require the vendor model's original architecture.
        del options["hf-overrides"]
        # The V1 scheduler validates 128 during construction and reads its
        # 256-token chunk limit before admitting the first request.
        options["long-prefill-token-threshold"] = 128
        options["served-model-name"] = "deepseek-v4-pro-0813-perf"
        if args.trace_dir:
            env["DSV4_CAPTURE_ARM"] = "E"
            env["DSV4_CAPTURE_SESSION"] = args.trace_dir.name
            env["DSV4_CAPTURE_ROOT"] = str(args.trace_dir.resolve())
            options["profiler-config"] = json.dumps(
                {
                    "profiler": "torch",
                    "torch_profiler_dir": str(args.trace_dir.resolve()),
                    "ignore_frontend": True,
                    "torch_profiler_with_stack": False,
                    "torch_profiler_record_shapes": True,
                    "torch_profiler_with_memory": False,
                    "torch_profiler_dump_cuda_time_total": False,
                    "torch_profiler_use_gzip": True,
                    "delay_iterations": 0,
                    "max_iterations": 0,
                }
            )
        if args.registration_dir:
            env["FL_DSV4_RANKS"] = str(args.registration_dir.resolve())
        options["compilation-config"] = json.dumps(
            {
                "mode": 0,
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [*range(1, 17), 24, 29, 32, 48, 64],
            }
        )
        env.update(
            USE_FLAGTUNE_COST_MODEL="0", DSV4_PP_DECODE_BATCH="16", OMP_NUM_THREADS="1"
        )
        if args.runtime_dir:
            inherited = os.environ.get("PYTHONPATH")
            env["PYTHONPATH"] = os.pathsep.join(
                filter(None, (str(args.runtime_dir.resolve()), inherited))
            )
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
        ]
    )
    if args.mode == "eager":
        argv.append("--enforce-eager")
    if args.node_rank:
        argv.append("--headless")
    if args.trust_remote_code:
        argv.append("--trust-remote-code")
    if args.mode == "k7b":
        prepare = (
            Path(__file__).resolve().parents[1]
            / "vllm_fl"
            / "models"
            / "deepseek_v4_k7b"
            / "prepare.py"
        )
        prefix = [sys.executable, str(prepare), "--profile", args.profile]
        if args.prepare_only:
            prefix.append("--prepare-only")
        argv = [*prefix, "--", *argv]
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
    parser.add_argument("--mode", choices=("eager", "k7b"), default="eager")
    parser.add_argument(
        "--runtime-dir", type=Path, help="Optional exported K7b dependencies"
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Check native sources and build the K7b dispatcher without serving",
    )
    parser.add_argument(
        "--registration-dir",
        type=Path,
        help="A fresh per-host directory for rank receipts",
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        help="Enable the opt-in torch profiler on a short-profile server",
    )
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print a plan without accessing weights or accelerators",
    )
    args = parser.parse_args()
    if args.trace_dir and (args.mode != "k7b" or args.profile != "short"):
        parser.error("Trace capture requires --mode k7b --profile short")
    if args.registration_dir and args.mode != "k7b":
        parser.error("Worker receipts require --mode k7b")
    if args.mode == "eager" and (args.runtime_dir or args.prepare_only):
        parser.error("--runtime-dir and --prepare-only require --mode k7b")
    if args.max_num_seqs is None:
        args.max_num_seqs = 64 if args.mode == "k7b" else 16
    if args.mode == "k7b" and args.max_num_seqs != 64:
        parser.error("K7b uses 64 sequence slots and a separate decode quota")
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
        if not args.prepare_only:
            check_checkpoint(args.model)
            if args.mode == "k7b":
                verify_k7b_checkpoint(args.model)
        check_runtime()
    except (ValueError, OSError, metadata.PackageNotFoundError) as error:
        parser.error(str(error))
    if args.registration_dir and not args.prepare_only:
        args.registration_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.execvpe(argv[0], argv, {**os.environ, **env})


if __name__ == "__main__":
    main()
