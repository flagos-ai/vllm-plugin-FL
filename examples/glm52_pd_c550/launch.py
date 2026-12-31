# SPDX-License-Identifier: Apache-2.0
"""Start exactly one vLLM worker group or the P0 router inside a prepared container."""

import argparse
import ipaddress
import json
import os
import shlex
from collections.abc import Mapping
from pathlib import Path

ROOT = Path("/opt/glm52/runtime")
WEIGHTS = "/models/GLM-5.2-W8A8-INT8"
LOG = Path("/var/log/glm52-pd")
ROLES = ("p0", "p1", "d0", "d1")
PROFILES = ("short", "mid", "long")
# KV bytes, max sequences, partial prefill limit, captured batch sizes.
CONFIG = {
    "short": {
        "p": (7500000000, 25, 4096, [1, 14, 25]),
        "d": (15200000000, 32, 256, [1, 14, 32]),
        "router": (79040, 163840, 32),
    },
    "mid": {
        "p": (7500000000, 25, 8192, [1, 14, 25]),
        "d": (16150000000, 10, 256, [1, 4, 10]),
        "router": (79040, 174080, 32),
    },
    "long": {
        "p": (7000000000, 2, 8192, [1, 2]),
        "d": (10050000000, 3, 256, [1, 3]),
        "router": (131200, 199680, 3),
    },
}


def addresses(env):
    hosts = {key: str(ipaddress.IPv4Address(env[key.upper() + "_IP"])) for key in ROLES}
    if len(set(hosts.values())) != 4:
        raise ValueError("P0/P1/D0/D1 must be four different hosts")
    return hosts


def pack(x):
    return json.dumps(x, separators=(",", ":"))


def worker_args(role, profile, hosts):
    side, node = role
    prefill = side == "p"
    pp = profile == "long"
    budget, seqs, threshold, sizes = CONFIG[profile][side]
    extra = {"num_workers": 4}
    if pp:
        extra["paired_pp_stages"] = True
    transfer = {
        "kv_connector": "FlagCXConnector",
        "kv_role": "kv_producer" if prefill else "kv_consumer",
        "engine_id": "glm52-prefill" if prefill else "glm52-decode",
        "kv_connector_extra_config": extra,
    }
    args = [
        "/opt/conda/bin/vllm",
        "serve",
        WEIGHTS,
        "--host",
        "0.0.0.0",
        "--port",
        "9841" if prefill else "9842",
        "--served-model-name",
        "glm52",
        "--reasoning-parser",
        "glm47",
        "--tensor-parallel-size",
        "8" if pp else "16",
    ]
    if pp:
        args.extend(["--pipeline-parallel-size", "2"])
    args.extend(
        [
            "--distributed-executor-backend",
            "mp",
            "--nnodes",
            "2",
            "--node-rank",
            node,
            "--master-addr",
            hosts[side + "0"],
            "--master-port",
            "23731" if prefill else "23732",
            "--max-model-len",
            "67584",
        ]
    )
    if not prefill:
        args.extend(["--hf-overrides", pack({"max_position_embeddings": 67584})])
    args.extend(
        [
            "--gpu-memory-utilization",
            "0.90" if pp else "0.93",
            "--kv-cache-memory-bytes",
            str(budget),
            "--max-num-seqs",
            str(seqs),
            "--max-num-batched-tokens",
            "8192" if prefill else "256",
            "--long-prefill-token-threshold",
            str(threshold),
            "--watermark",
            "0",
            "--no-enable-prefix-caching",
            "--compilation-config",
            pack(
                {
                    "custom_ops": ["+sparse_attn_indexer"],
                    "cudagraph_mode": "FULL_DECODE_ONLY",
                }
            ),
            "--cudagraph-capture-sizes",
            *map(str, sizes),
        ]
    )
    if not pp:
        args.extend(
            [
                "--profiler-config",
                pack(
                    {
                        "profiler": "torch",
                        "torch_profiler_dir": str(LOG / "profile"),
                        "torch_profiler_use_gzip": False,
                        "torch_profiler_record_shapes": True,
                        "torch_profiler_with_stack": False,
                        "torch_profiler_dump_cuda_time_total": False,
                        "torch_profiler_with_memory": False,
                        "ignore_frontend": True,
                    }
                ),
            ]
        )
    args.extend(["--kv-transfer-config", pack(transfer)])
    if node == "1":
        args.append("--headless")
    return args


def router_args(profile, hosts):
    p_budget, d_budget, slots = CONFIG[profile]["router"]
    return [
        "/opt/conda/bin/python",
        str(ROOT / "pd/router.py"),
        "--host",
        "0.0.0.0",
        "--port",
        "9840",
        "--prefill",
        f"http://{hosts['p0']}:9841",
        "8998",
        hosts["p1"],
        "--decode",
        f"http://{hosts['d0']}:9842",
        "--admission",
        "lookahead",
        "--p-tokens",
        str(p_budget),
        "--d-tokens",
        str(d_budget),
        "--d-slots",
        str(slots),
    ]


def runtime_env(source: Mapping[str, str], role, profile, hosts):
    env = dict(source)
    # Keep the public image's SDK and vLLM, but exclude model-specific switches.
    for key in (
        "VLLM_FL_FLAGTREE_QWEN3VL_WARMUP_COMPAT",
        "VLLM_USE_FLAGGEMS",
        "VLLM_FL_METAX_QWEN3VL_MCTLLASS_GEMM2",
        "VLLM_PP_LAYER_PARTITION",
        "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB",
        "TRITON_CACHE_DIR",
    ):
        env.pop(key, None)
    interface = env["PD_IFACE"]
    env.update(
        {
            "VLLM_HOST_IP": hosts[role],
            "VLLM_PLUGINS": "fl",
            "VLLM_FL_FLAGOS_BLACKLIST": "layer_norm,native_layer_norm,log_softmax,sort,sort_stable,argsort,index_select,exponential_",
            "FLAGCX_LIB_PATH": str(ROOT / "flagcx/build/lib/libflagcx.so"),
            "FLAGCX_SOCKET_IFNAME": interface,
            "FLAGCX_USE_HETERO_COMM": "1",
            "GLOO_SOCKET_IFNAME": interface,
            "MCCL_SOCKET_IFNAME": interface,
            "PYTHONPATH": f"{ROOT}/flagcx:{ROOT}/lib",
        }
    )
    if profile == "long":
        env["VLLM_PP_LAYER_PARTITION"] = "42,36"
    if role.startswith("d") or profile != "long":
        env["VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"] = (
            "64" if role.startswith("d") else "256"
        )
    for prefix in ("MCCL_", "NCCL_"):
        options = {
            "IB_HCA": env["PD_HCA"],
            "IB_GID_INDEX": env["PD_GID"],
            "DEBUG": "INFO",
            "DEBUG_SUBSYS": "INIT,NET",
            "BUFFSIZE": "1048576",
            "MAX_P2P_NCHANNELS": "8",
        }
        if role.startswith("d"):
            options.update({"CROSS_NIC": "0", "MAX_NCHANNELS": "16"})
        env.update({prefix + k: v for k, v in options.items()})
    return env


def deployment():
    role, profile = os.environ["ROLE"], os.environ["PROFILE"]
    if role not in ROLES or profile not in PROFILES:
        raise ValueError((role, profile))
    if (ROOT / "installed").read_text().split() != [role, profile]:
        raise RuntimeError("Role/profile does not match the installed plugin")
    return role, profile, addresses(os.environ)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=("worker", "router"))
    a = parser.parse_args()
    role, profile, hosts = deployment()
    if a.component == "router":
        if role != "p0":
            raise SystemExit("Start the router on p0 only")
        cmd = router_args(profile, hosts)
    else:
        cmd = worker_args(role, profile, hosts)
    print(shlex.join(cmd), flush=True)
    os.execve(cmd[0], cmd, runtime_env(os.environ, role, profile, hosts))
