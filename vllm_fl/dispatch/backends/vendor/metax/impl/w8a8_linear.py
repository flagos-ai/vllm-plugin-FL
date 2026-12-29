# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MetaX INT8 Linear using native prefill GEMM and the existing FGV fallback."""

from functools import lru_cache

from vllm_fl.models.deepseek_v41.metax_tuning import (
    USE_C550_DP2_64K_TUNING,
    int8_projection_tile,
    use_native_int8_projection,
)


@lru_cache(maxsize=1)
def _native_gemm():
    try:
        from mctlassEx import ScaledGEMM
    except (ImportError, OSError):
        return None
    return ScaledGEMM()


def is_available():
    from vllm.platforms import current_platform

    if getattr(current_platform, "vendor_name", None) != "metax":
        return False
    import flaggems_vllm

    return callable(getattr(flaggems_vllm, "triton_scaled_mm", None))


def w8a8_scaled_mm(a, b, scale_a, scale_b, *, bias=None, out_dtype):
    import torch
    from flaggems_vllm import triton_scaled_mm

    if a.dtype != torch.int8 or b.dtype != torch.int8:
        raise TypeError("MetaX W8A8 scaled GEMM requires INT8 operands")
    # The local shared expert stores both weights in native column-major
    # form. Leave the contiguous, ordinary TP8 projection choices untouched.
    local_shared = (
        USE_C550_DP2_64K_TUNING
        and a.shape[0] == 1024
        and (a.shape[1], b.shape[1]) in ((5120, 4608), (288, 5120))
        and b.stride() == (1, b.shape[0])
    )
    if (
        (local_shared or use_native_int8_projection(a.shape[0], a.shape[1], b.shape[1]))
        and out_dtype == torch.bfloat16
        and bias is None
        and a.is_cuda
        and a.is_contiguous()
        and a.device == b.device == scale_a.device == scale_b.device
        and (b.is_contiguous() or (b.stride(0) == 1 and b.stride(1) == b.shape[0]))
        and scale_a.dtype == scale_b.dtype == torch.float32
        and scale_a.numel() == a.shape[0]
        and scale_b.numel() == b.shape[1]
        and scale_a.is_contiguous()
        and scale_b.is_contiguous()
        and torch.cuda.get_device_name(a.device).replace(" ", "_") == "MetaX_C550"
    ):
        native = _native_gemm()
        if native is not None:
            m, k = a.shape
            n = b.shape[1]
            # The loader's contiguous [K,N] remains the decode representation.
            # Include this transient column-major conversion in prefill cost;
            # no mutable weight cache or load-time format change is introduced.
            if b.is_contiguous():
                import flag_gems

                native_weight = flag_gems.contiguous(b.t()).t()
            else:
                native_weight = b
            output = torch.empty((m, n), dtype=out_dtype, device=a.device)
            native(
                [m, n, k],
                a,
                native_weight,
                output,
                scale_a.reshape(m, 1),
                scale_b.reshape(1, n),
                None,
            )
            return output
    if local_shared:
        raise NotImplementedError("local shared expert requires the C550 scaled GEMM")
    block_m, block_n, block_k = int8_projection_tile(a.shape[0], a.shape[1], b.shape[1])
    return triton_scaled_mm(
        a,
        b,
        scale_a,
        scale_b,
        out_dtype=out_dtype,
        bias=bias,
        block_size_m=block_m,
        block_size_n=block_n,
        block_size_k=block_k,
        use_heuristic=False,
    )
