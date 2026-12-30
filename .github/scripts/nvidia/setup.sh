#!/bin/bash
# Copyright (c) 2025 BAAI. All rights reserved.
# Install this checkout without changing the image's native vLLM CUDA/FL runtime.
set -euo pipefail

git config --global --add safe.directory "$(pwd)"

# Check the native worker API before installing the editable checkout.
python3 - <<'CHECK'
import sys
from importlib.metadata import version
from packaging.version import Version

if not (3, 11) <= sys.version_info[:2] <= (3, 14):
    sys.exit(f"NVIDIA CI requires Python 3.11–3.14, got {sys.version.split()[0]}")
native = Version(version("vllm"))
if native.base_version != "0.36.0" or native.is_prerelease:
    sys.exit(f"NVIDIA CI requires vLLM 0.36.0, got {native}")
CHECK

# The CI image already supplies the runtime paths, dependencies and test tools.
python3 -m pip install --break-system-packages --no-index --no-build-isolation --no-deps -e .

# Check editable resolution without prepending the working directory to sys.path.
python3 -P - <<'CHECK'
import json
import os
import subprocess
import sys
from importlib.metadata import distribution, entry_points, version
from importlib.util import find_spec
from pathlib import Path

import flagcx
import torch
import triton
import vllm._C_stable_libtorch
from vllm.platforms import current_platform
import vllm_fl

assert Path(vllm_fl.__file__).resolve() == Path("vllm_fl/__init__.py").resolve(), vllm_fl.__file__
for group, target in (("vllm.platform_plugins", "register"), ("vllm.general_plugins", "register_model")):
    entries = [ep.value for ep in entry_points(group=group, name="fl")]
    assert entries == [f"vllm_fl:{target}"], (group, entries)

assert Path(triton.__file__).is_relative_to("/opt/fl-runtime/triton")
assert torch.distributed.is_backend_available("flagcx")
assert current_platform.vendor_name == "nvidia"
assert current_platform.dist_backend == "flagcx"

# Warn once on drift from the tested image. FlagTree supplies the active Triton.
versions = [
    ("torch", version("torch").split("+")[0], "2.14.0"),
    ("flag-gems", version("flag-gems"), "5.6.0.dev0+gbc97c4f42"),  # 2026-12-26 UTC
    ("flaggems-vllm", version("flaggems-vllm"), "0.3.0.dev1"),
    ("flagtree", version("flagtree"), "0.8.0"),
    ("flagcx", version("flagcx"), "0.15.0rc1"),
    ("triton", triton.__version__, "3.8.0"),
]
# The image wheels may omit VCS metadata. Keep their build pins distinct
# from commits actually recovered from the installed packages.
pins = {
    "flag-gems": "bc97c4f42c34327472d233561a4b5c3b924a5059",  # 2026-12-26 UTC
    "flaggems-vllm": "ced601d4cd0f037aacb7019293571924070fc220",  # 2026-12-26 UTC
    "flagtree": "488322f7505f0241cb47832f90b50ceecdad43f8",  # 2026-12-07 UTC
    "flagcx": "181edc2747bc3f8460e49538a3b533f44e53c958",  # 2026-12-07 UTC
}
checkout = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
commits = {
    "vllm-plugin-fl": checkout.stdout.strip() if checkout.returncode == 0 else None,
    "vllm": os.getenv("VLLM_BUILD_COMMIT"),
    "torch": torch.version.git_version,
}
modules = {"vllm-plugin-fl": "vllm_fl", "flagtree": "triton"}
stack = {"python": sys.version.split()[0], "cuda": torch.version.cuda, "packages": {}}
for name in ["vllm-plugin-fl", "vllm", *(item[0] for item in versions)]:
    provider = "flagtree" if name == "triton" else name
    dist = distribution(provider)
    spec = find_spec(modules.get(name, name.replace("-", "_")))
    vcs = json.loads(dist.read_text("direct_url.json") or "{}").get("vcs_info", {})
    stack["packages"][name] = {
        "version": triton.__version__ if name == "triton" else dist.version,
        "path": str(Path(spec.origin).resolve()) if spec and spec.origin else None,
        "commit": commits.get(name) or vcs.get("commit_id"),
        "image_pin": pins.get(provider),
    }
report = json.dumps(stack, indent=2)
print("NVIDIA runtime manifest", report, sep="\n")
if summary := os.getenv("GITHUB_STEP_SUMMARY"):
    with open(summary, "a", encoding="utf-8") as stream:
        print("### NVIDIA runtime", "~~~json", report, "~~~", sep="\n", file=stream)
    # The E2E workflow already archives this directory.
    path = Path("test-results/logs/nvidia-runtime.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report + "\n", encoding="utf-8")

drift = [f"{name} {got} (tested {ref})" for name, got, ref in versions if got != ref]
if drift:
    print("::warning::NVIDIA dependency versions differ: " + ", ".join(drift))
CHECK

# The dsw-hosted runners cap /dev/shm at ~64MB regardless of --ipc=host /
# --shm-size (verified: both flags reach docker create yet df still shows
# 63M). tmpfs charges 4KB per POSIX semaphore file, and the unit pass's 16
# xdist workers x flag_gems' ~1k libentry locks exceed ~15.7K files. The
# job container is privileged, so remount a private 32g tmpfs — but ONLY
# when the inherited shm is too small for the burst; hosts with a real
# large shm (a100 pool) are left untouched.
shm_kb=$(df -k --output=avail /dev/shm | tail -1 | tr -d ' ')
if [ "${shm_kb:-0}" -lt 1048576 ] 2>/dev/null; then
    mount -t tmpfs -o size=32g,mode=1777 tmpfs /dev/shm
    echo "remounted /dev/shm at 32g (inherited avail was ${shm_kb}KB)"
    df -h /dev/shm | tail -1
fi
