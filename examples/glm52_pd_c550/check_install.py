# SPDX-License-Identifier: Apache-2.0
"""Check the isolated install without initializing a GPU or a communicator."""

import ctypes
import hashlib
import json
import sys
from importlib import import_module, metadata, util
from pathlib import Path

ROOT = Path("/opt/glm52/runtime")


def check_native(role, profile):
    lock = json.loads(Path(__file__).with_name("native_dependencies.json").read_text())
    for name, version in lock["distributions"].items():
        if metadata.version(name) != version:
            raise RuntimeError(f"{name} must match {version}")
    for file, wanted in lock["files"].items():
        with open(file, "rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != wanted:
            raise RuntimeError(f"Native dependency mismatch: {file}")
    print(f"Verified {len(lock['files'])} native dependencies")

    if profile == "short" and role in ("d0", "d1"):
        # Load torch's shared libraries before resolving the C++ extension.
        import torch
        from mctlassEx import FusedMoeGEMM

        w13 = import_module("glm52_mctlass_swiglu_epilogue")
        if not Path(w13.__file__).resolve().is_relative_to(ROOT / "lib"):
            raise RuntimeError(f"Unexpected W13 module: {w13.__file__}")
        if not callable(w13.run) or not callable(FusedMoeGEMM.get_kernel_m):
            raise RuntimeError("Missing short decode projection entry points")
        print("Verified short decode W13 and W2", torch.__version__, w13.__file__)


def check(source, role, profile):
    check_native(role, profile)
    for package, module, wanted in (
        ("vllm-plugin-fl", "vllm_fl", "0.2.0+g4d4645b33"),
        ("flag_gems", "flag_gems", "0.0+gf89952b8a"),
        ("flagtree", "triton", "0.5.1+metax3.0"),
    ):
        actual = metadata.version(package)
        spec = util.find_spec(module)
        if actual != wanted or not spec or not Path(spec.origin).is_relative_to(ROOT):
            raise RuntimeError(f"{package}: {actual}, {spec}")
        print(module, actual, spec.origin)

    # Fail before loading the model if generic warm-up cannot create the
    # decorator used in vllm.models.minimax_m3.common.ops.index_topk.
    import triton

    decorator = triton.jit(do_not_specialize_on_alignment=["seq_lens", "prefix_lens"])
    if not callable(decorator):
        raise RuntimeError("Invalid FlagTree warm-up decorator")
    print("Verified FlagTree JIT warm-up signature")
    total = 0
    digest = hashlib.sha256()
    for file in sorted(source.rglob("*")):
        if file.suffix not in {".py", ".json", ".yaml"} or "__pycache__" in file.parts:
            continue
        name = file.relative_to(source)
        installed = ROOT / "lib" / "vllm_fl" / name
        content = file.read_bytes()
        if not installed.is_file() or installed.read_bytes() != content:
            raise RuntimeError(f"Missing or changed plugin component: {name}")
        digest.update(str(name).encode() + b"\0" + hashlib.sha256(content).digest())
        total += 1
    print(f"Plugin files={total}, digest={digest.hexdigest()}")
    cx = ctypes.CDLL(str(ROOT / "flagcx/build/lib/libflagcx.so"))
    for name in (
        "EngineCreate",
        "GetConn",
        "Register",
        "BatchWriteSync",
        "GetPort",
        "StartServer",
        "EngineDestroy",
    ):
        getattr(cx, "flagcxP2pRpc" + name)


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
