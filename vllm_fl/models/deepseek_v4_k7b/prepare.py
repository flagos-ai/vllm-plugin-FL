# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Build an isolated, process-lifetime K7b runtime on a MetaX host."""

import argparse
import os
import shlex
import subprocess
import sys
import sysconfig
from importlib import metadata, util
from pathlib import Path
from tempfile import TemporaryDirectory

from k7b_adapter.compose import compose

HERE = Path(__file__).resolve().parent
KERNELS = HERE / "kernels"
VERSIONS = {
    "torch": "2.10.0+metax3.8.2.2",
    "vllm": "0.28.0",
    "vllm-metax": "0.28.0+g666b8f.d20260929.maca3.8.2.401.torch2.10.0",
}
# Exact component sets. Never allow arbitrary per-package version mixing.
NATIVE = {
    "flag-gems": "5.5.0.dev0+g63d484c8c.d20261106",
    "flaggems-vllm": "0.3.0.dev1",
    "flagtree": "0.7.0+metax.git317a0249",
    "greenlet": "3.5.6",
    "sqlalchemy": "2.0.57",
}
ARCHIVE = {
    "flag-gems": "5.5.0.dev0+gc2b27429b",
    "flaggems-vllm": "0.3.0.dev1",
    "flagtree": "0.7.0+metax",
    "greenlet": "3.5.6",
    "sqlalchemy": "2.0.55",
}
PUBLIC = {**ARCHIVE, "flagtree": "0.7.0+metax.git317a0249"}
CONTROLS = {
    "DSV4_PP_STATIC_Q16_FILE": 1,
    "DSV4_PP_HISTORY_MODE_FILE": 1,
    "DSV4_PP_PREFILL_LIMIT_FILE": 256,
    "DSV4_PP_DEPTH_FILE": 4,
    "DSV4_PP_INPUT_FENCE_FILE": 1,
    "DSV4_UNIT_MAP_FILE": 1,
    "DSV4_ROW_MODE_FILE": 2,
    "DSV4_METADATA_GRAPH_FILE": 2,
    "DSV4_PP_DECODE_BATCH_FILE": 16,
}


def package(name):
    spec = util.find_spec(name)
    if not spec or not spec.origin:
        raise RuntimeError(f"Missing package {name}")
    return Path(spec.origin).resolve().parent


def check_versions():
    for name, expected in VERSIONS.items():
        observed = metadata.version(name)
        if name == "vllm" and observed == "0.28.0+empty":
            continue
        if observed != expected:
            raise RuntimeError(f"Expected {name} {expected}, got {observed}")
    found = {name: metadata.version(name) for name in PUBLIC}
    if found not in (PUBLIC, ARCHIVE, NATIVE):
        raise RuntimeError(f"Unexpected K7b operator component set: {found}")
    flavor = "public" if found == PUBLIC else "native" if found == NATIVE else "archive"
    print("Operator set:", flavor, found, flush=True)
    for name in ("flag_gems", "flaggems_vllm", "triton", "greenlet", "sqlalchemy"):
        package(name)
    # The vendor image also ships Triton. Check the actual compiler selected
    # by Python against FlagTree's distribution before building anything.
    tree = metadata.distribution("flagtree")
    if Path(tree.locate_file("triton")).resolve() != package("triton"):
        raise RuntimeError("Put the FlagTree Triton package first on PYTHONPATH")
    # Loading the compiler and the MetaX backend here does not launch a device.
    # Probe the concrete interfaces used by the worker, not just version strings.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import triton, sqlalchemy, greenlet; "
            "from triton.backends.metax.compiler import MACAOptions; "
            "from triton.compiler.compiler import CompiledKernel; "
            "from triton.runtime.jit import JITFunction",
        ],
        check=True,
    )


def build_dispatch(root):
    """Compile the host-side PyTorch dispatcher against the current C++ ABI."""
    torch = package("torch")
    sdk = Path(
        os.environ.get("MACA_PATH") or os.environ.get("MACA_HOME") or "/opt/maca"
    )
    if not (sdk / "include/mcr/mc_runtime.h").is_file():
        raise RuntimeError(
            "Set MACA_PATH to the MACA SDK containing include/mcr/mc_runtime.h"
        )
    includes = [
        Path(sysconfig.get_path("include")),
        torch / "include",
        torch / "include/torch/csrc/api/include",
        sdk / "include",
        sdk / "include/mcr",
        sdk / "include/cuda",
        sdk / "tools/cu-bridge/include",
    ]
    libs = [torch / "lib", sdk / "lib", sdk / "lib64"]
    abi = (
        subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))",
            ],
            text=True,
        )
        .strip()
        .splitlines()[-1]
    )
    if abi not in ("0", "1"):
        raise RuntimeError("Could not determine PyTorch C++ ABI")
    target = root / "ds_cpp_dispatch.so"
    command = [
        *shlex.split(os.getenv("CXX") or "c++"),
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-shared",
        "-DNDEBUG",
        "-DUSE_MACA",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        *(f"-I{path}" for path in includes if path.is_dir()),
        str(KERNELS / "ds_cpp_dispatch.cpp"),
        *(f"-L{path}" for path in libs if path.is_dir()),
        *(f"-Wl,-rpath,{path}" for path in libs if path.is_dir()),
        "-ltorch",
        "-ltorch_cpu",
        "-ltorch_cuda",
        "-ltorch_python",
        "-lc10",
        "-lc10_cuda",
        "-lmcruntime",
        "-o",
        str(target),
    ]
    subprocess.run(command, check=True)
    if not target.is_file():
        raise RuntimeError("C++ dispatcher build did not produce the expected module")
    # Test binary loading without registering operators in the serving process.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, torch; sys.path.insert(0, sys.argv[1]); "
            "import ds_cpp_dispatch as d; assert callable(d.set_handler)",
            str(root),
        ],
        check=True,
    )


def controls(root, profile):
    settings = CONTROLS.copy()
    if profile == "long":
        settings["DSV4_64K_ADMISSION_FILE"] = 18
    env = {}
    for name, number in settings.items():
        path = root / name
        path.write_text(f"{number}\n")
        env[name] = str(path)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=("short", "mid", "long"))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command[:3] != ["--", "vllm", "serve"]:
        parser.error("Run through examples/deepseek_v4_pro_metax.py --mode k7b")
    if not __debug__:
        raise RuntimeError("K7b requires Python assertions enabled")
    check_versions()
    with TemporaryDirectory(prefix="fl-dsv4-") as work:
        root = Path(work).resolve() / "runtime"
        compose(
            {name: package(name) for name in ("vllm", "vllm_metax")}, root, args.profile
        )
        build_dispatch(root)
        env = os.environ.copy()
        env.pop("DSV4_64K_ADMISSION_FILE", None)
        env.update(controls(root, args.profile))
        env["FL_DSV4_K7B_ROOT"] = str(root)
        env["FL_DSV4_PROFILE"] = args.profile
        paths = [str(root), str(KERNELS), env.get("PYTHONPATH")]
        env["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
        print(
            f"K7b {args.profile}: verified MetaX V1 sources and built host dispatcher",
            flush=True,
        )
        if args.prepare_only:
            return 0
        # The vLLM child and all of its subprocesses share this import tree.
        # A container stop targets PID 1. Forward termination to vLLM and
        # keep the isolated source tree alive until all its workers exit.
        import signal

        with subprocess.Popen(args.command[1:], env=env) as server:

            def forward(signum, _frame):
                if server.poll() is None:
                    server.send_signal(signum)

            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, forward)
            return server.wait()


if __name__ == "__main__":
    raise SystemExit(main())
