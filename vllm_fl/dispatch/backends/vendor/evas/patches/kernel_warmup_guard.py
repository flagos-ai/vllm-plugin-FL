# Copyright (c) 2026 BAAI. All rights reserved.
"""Neutralize CUDA-only, capability-gated JIT warmups on the LPU platform.

``kernel_warmup`` gates two JIT warmups on ``has_device_capability(90)``:
``_warmup_ll_bf16_router_gemm`` (cute-dsl ll_bf16 router GEMM) and
``flashinfer_autotune``. The LPU platform reports capability 9.0, so both
branches run, but their CUDA-only entry points read ``Stream.cuda_stream``
(the LPU stream exposes ``lpu_stream``) and abort engine init. Rebind those
two module globals to no-ops when the platform is not CUDA-alike; the
upstream function bodies and every other warmup stay untouched.
"""

from __future__ import annotations

from vllm.logger import init_logger

logger = init_logger(__name__)

from ._patch_utils import record_binding

_PATCH_FLAG = "_fl_lpu_warmup_guard"
_GATED_NAMES = ("_warmup_ll_bf16_router_gemm", "flashinfer_autotune")
# Warm CUDA Triton GDN/ViT/M-RoPE kernels without a device guard; EVAS
# replaces those kernels, so skip them here.
_DEVICE_GATED_NAMES = ("qwen_triton_warmup", "qwen_vl_triton_warmup")


def _is_cuda_alike() -> bool:
    from vllm.platforms import current_platform

    return current_platform.is_cuda_alike()


def _noop(*args, **kwargs) -> None:
    return None


def patch_kernel_warmup_guard() -> bool:
    """Disable the CUDA-only capability-gated warmups (idempotent)."""
    if _is_cuda_alike():
        return False
    import vllm.model_executor.warmup.kernel_warmup as kernel_warmup

    if getattr(kernel_warmup, _PATCH_FLAG, False):
        return False
    record_binding(kernel_warmup, _PATCH_FLAG)
    setattr(kernel_warmup, _PATCH_FLAG, True)

    patched = []
    for name in _GATED_NAMES + _DEVICE_GATED_NAMES:
        if getattr(kernel_warmup, name, None) is None:
            continue
        record_binding(kernel_warmup, name)
        setattr(kernel_warmup, name, _noop)
        patched.append(name)
    logger.info(
        "LPU: disabled CUDA-only warmups: %s",
        ", ".join(patched),
    )
    return True
