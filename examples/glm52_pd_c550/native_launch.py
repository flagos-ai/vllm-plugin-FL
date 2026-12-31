# SPDX-License-Identifier: Apache-2.0
"""Run one side of the short C550 reference deployment without the FlagOS runtime."""

import argparse
import json
import os
import shlex
from pathlib import Path

import launch

PLUGINS = "metax,metax_attn_backends,metax_enhanced_model,metax_out_of_tree"
SITE = "/opt/native/site:/opt/vllm:/glm:/opt/native"


def native_args(role, hosts):
    # Share the workload, graph buckets, KV budgets and profiler with the
    # short deployment. Only the native transport and observers differ.
    args = launch.worker_args(role, "short", hosts)
    idx = args.index("--kv-transfer-config") + 1
    transfer = json.loads(args[idx])
    transfer["kv_connector"] = "MooncakeConnector"
    transfer["kv_connector_extra_config"] = {
        "num_workers": 4,
        "mooncake_protocol": "rdma",
    }
    args[idx] = launch.pack(transfer)
    # MetaX uses BF16 indexer keys for "auto". Set the indexer explicitly
    # without changing the BF16 main MLA cache or W8A8 weights.
    args[idx + 1 : idx + 1] = [
        "--attention-config",
        launch.pack({"indexer_kv_dtype": "fp8"}),
        "--block-size",
        "64",
        "--worker-cls",
        "native_worker.Rank0Only",
    ]
    return args


def native_env(source, role, hosts):
    env = launch.runtime_env(source, role, "short", hosts)
    for key in list(env):
        if key.startswith(("VLLM_FL_", "FLAG", "VLLM_USE_FLAG", "VLLM_METAX_")):
            del env[key]
    env.update(
        PYTHONPATH=SITE,
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_PLUGINS=PLUGINS,
        VLLM_METAX_SUPPORTS_FP8="1",
        USE_PRECOMPILED_KERNEL="1",
        VLLM_USE_V2_MODEL_RUNNER="0",
        VLLM_MOONCAKE_BOOTSTRAP_PORT="28998",
        VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT="480",
        MC_GID_INDEX=env["PD_GID"],
        NCCL_SOCKET_IFNAME=env["PD_IFACE"],
        MCCL_RAS_ENABLE="0",
    )
    return env


def plan(source):
    role = source["ROLE"]
    if role not in launch.ROLES or source["PROFILE"] != "short":
        raise ValueError("Use p0, p1, d0 or d1 with PROFILE=short")
    if not source["PD_IFACE"] or not source["PD_HCA"] or not source["PD_GID"].isdigit():
        raise ValueError("Check PD_IFACE, PD_HCA and PD_GID")
    hosts = launch.addresses(source)
    return native_args(role, hosts), native_env(source, role, hosts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the launch plan only"
    )
    opts = parser.parse_args()
    args, env = plan(os.environ)
    print(shlex.join(args), flush=True)
    if opts.dry_run:
        return
    profile = launch.LOG / "profile"
    profile.mkdir(parents=True, exist_ok=True)
    if any(profile.iterdir()) or any(launch.LOG.glob("worker-*.jsonl")):
        raise RuntimeError("Use a fresh output directory per role")
    if not Path(launch.WEIGHTS, "config.json").is_file():
        raise RuntimeError("Mount the verified GLM checkpoint")
    os.execve(args[0], args, env)


if __name__ == "__main__":
    main()
