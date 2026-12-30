# SPDX-License-Identifier: Apache-2.0
"""Build the short decode gate/up projection in an isolated MACA include tree."""

import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

SDK_HEADER = Path(
    "mctlass/epilogue/threadblock/maca_moe_epilogue_direct_store/"
    "maca_moe_epilogue_direct_store_i8_tn_16x128_1stage.h"
)
SDK_DIGEST = "d5dec04d2ff420efad789fede46efcb4f9bcc97967c66a040e53429176d79671"
MODULE = "glm52_mctlass_swiglu_epilogue"


def prepare(include: Path, shadow: Path) -> None:
    """Specialize just the two-lane output transform. Never edit the installation."""
    src = (include / SDK_HEADER).read_bytes()
    if hashlib.sha256(src).hexdigest() != SDK_DIGEST:
        raise RuntimeError("Unexpected MCTlass 16x128 INT8 epilogue in MACA SDK")
    text = src.decode()
    begin = "out[0] *= b_scale[0] * a_scale[i];"
    end = "out[1] *= b_scale[1] * a_scale[i];"
    if text.count(begin) != 1 or text.count(end) != 1:
        raise RuntimeError("Expected one two-column dequantization block")
    i = text.index(begin)
    j = text.index(end, i) + len(end)
    # Retain the BF16 conversion between GEMM and SiLU. Both lanes contain
    # the same value, and the existing compact kernel reads the even lane.
    transform = """const float gate = float(maca_bfloat16((out[0] * a_scale[i]) * b_scale[0]));
            const float up = float(maca_bfloat16((out[1] * a_scale[i]) * b_scale[1]));
            const float value = (gate / (1.0f + __expf(-gate))) * up;
            out[0] = value;
            out[1] = value;"""
    header = shadow / SDK_HEADER
    header.parent.mkdir(parents=True, exist_ok=True)
    header.write_text(text[:i] + transform + text[j:])


def build(dest: Path) -> None:
    from torch.utils.cpp_extension import load

    include = Path(os.environ.get("MACA_PATH", "/opt/maca")) / "include"
    src = Path(__file__).resolve().with_name("w13.cu")
    dest.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="glm52-w13-") as work:
        shadow = Path(work) / "include"
        prepare(include, shadow)
        module = load(
            name=MODULE,
            sources=[str(src)],
            build_directory=work,
            extra_include_paths=[str(shadow), str(include)],
            # This SDK selects the C550 MMA implementation via the xcore1000
            # family macro even when cu-bridge reports a more specific target.
            extra_cuda_cflags=[
                "-O3",
                "-D__MACA_ARCH__=1000",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            ],
        )
        if not callable(module.run):
            raise RuntimeError("Missing W13 entry point")
        out = dest / (MODULE + ".so")
        shutil.copyfile(module.__file__, out)
        print("Built W13 SwiGLU", hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
