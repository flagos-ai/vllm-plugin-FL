# SPDX-License-Identifier: Apache-2.0
"""One FlagTree kernel for both GLM-5.2 PD roles on MetaX."""

from importlib.metadata import version

import torch
import triton
import triton.language as tl

_LIBRARY = None
_OP = "_C_cache_ops::concat_mla_q"


@triton.jit
def glm52_concat_mla_q_kernel(
    ql_nope,
    q_pe,
    q_out,
    ns0,
    ns1,
    ps0,
    ps1,
    os0,
    os1,
    NS2: tl.constexpr,
    PS2: tl.constexpr,
    OS2: tl.constexpr,
    HEADS: tl.constexpr,
    NOPE: tl.constexpr,
    ROPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    # A program owns exactly one active (token, head). The two feature
    # intervals are independent and need no temporary or padding copy.
    row = tl.program_id(0).to(tl.int64)
    token = row // HEADS
    head = row % HEADS
    dst = q_out + token * os0 + head * os1
    left = tl.arange(0, BLOCK_N)
    x = tl.load(
        ql_nope + token * ns0 + head * ns1 + left * NS2, mask=left < NOPE, other=0
    )
    tl.store(dst + left * OS2, x, mask=left < NOPE)
    if ROPE > 0:
        right = tl.arange(0, BLOCK_P)
        y = tl.load(
            q_pe + token * ps0 + head * ps1 + right * PS2, mask=right < ROPE, other=0
        )
        tl.store(dst + (NOPE + right) * OS2, y, mask=right < ROPE)


def concat_mla_q(ql_nope, q_pe, q_out):
    """Write the active heads of a preallocated query buffer, returning None."""
    if ql_nope.ndim != 3 or q_pe.ndim != 3 or q_out.ndim != 3:
        raise ValueError("concat_mla_q expects three rank-3 tensors")
    tokens, heads, nope = ql_nope.shape
    rope = q_pe.shape[2]
    if (
        not heads
        or not nope
        or q_pe.shape[0] != tokens
        or q_pe.shape[1] not in (1, heads)
        or q_out.shape[0] != tokens
        or q_out.shape[1] < heads
        or q_out.shape[2] != nope + rope
    ):
        raise ValueError("concat_mla_q incompatible input, head or output dimensions")
    if (
        ql_nope.device.type != "cuda"
        or not ql_nope.device == q_pe.device == q_out.device
    ):
        raise ValueError(
            "all concat_mla_q tensors must reside on the same CUDA-compatible device"
        )
    if not ql_nope.dtype == q_pe.dtype == q_out.dtype or q_out.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        raise ValueError("concat_mla_q requires matching BF16, FP16 or FP32")
    if tokens == 0:
        return
    ns0, ns1, ns2 = ql_nope.stride()
    ps0, ps1, ps2 = q_pe.stride()
    os0, os1, os2 = q_out.stride()
    if min(ns0, ns1, ns2, ps0, ps1, ps2, os0, os1, os2) < 0:
        raise ValueError("negative strides are not supported")
    if not q_out.is_contiguous():
        span = 1
        for stride, size in sorted(zip(q_out.stride(), q_out.shape)):
            if size > 1:
                if stride < span:
                    raise ValueError("overlapping output elements")
                span += stride * (size - 1)
    storage = q_out.untyped_storage().data_ptr()
    if storage in (
        ql_nope.untyped_storage().data_ptr(),
        q_pe.untyped_storage().data_ptr(),
    ):
        raise ValueError("output storage must be separate from both inputs")
    if q_pe.shape[1] == 1:
        ps1 = 0
    # No shape-specific whitelist, autotuning, tensor allocation or host sync.
    with torch.cuda.device(ql_nope.device):
        glm52_concat_mla_q_kernel[(tokens * heads,)](
            ql_nope,
            q_pe,
            q_out,
            ns0,
            ns1,
            ps0,
            ps1,
            os0,
            os1,
            NS2=ns2,
            PS2=ps2,
            OS2=os2,
            HEADS=heads,
            NOPE=nope,
            ROPE=rope,
            BLOCK_N=triton.next_power_of_2(nope),
            BLOCK_P=triton.next_power_of_2(max(1, rope)),
            num_warps=2,
        )


def install():
    """Patch after vLLM extension load, before profiling, warm-up and graph capture."""
    global _LIBRARY
    if _LIBRARY is not None:
        return
    from triton.backends import backends

    import vllm._custom_ops  # noqa: F401 - load the original schema in isolated tests

    flagtree = version("flagtree")
    if set(backends) != {"metax"}:
        raise RuntimeError(f"Expected the FlagTree MetaX backend, got {list(backends)}")
    schema = torch._C._dispatch_find_schema_or_throw(_OP, "").schema()
    if len(schema.arguments) != 3 or len(schema.returns) != 0:
        raise RuntimeError(f"Unexpected concat_mla_q schema: {schema}")
    lib = torch.library.Library("_C_cache_ops", "IMPL")
    # Replace the device implementation behind the existing schema. This also
    # intercepts callers which kept a reference to the original OpOverload.
    lib.impl("concat_mla_q", concat_mla_q, "CUDA")
    _LIBRARY = lib  # Retain this handle for the entire worker lifetime.
    print(
        f"[GLM52] {_OP} -> glm52_concat_mla_q_kernel, FlagTree {flagtree}, metax",
        flush=True,
    )
