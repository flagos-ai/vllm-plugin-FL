# Copyright (c) 2026 BAAI. All rights reserved.

"""Hygon compatibility for the upstream vLLM V2 model runner.

Upstream vLLM enables breakable CUDA graphs by default for DeepSeek-V3.2
(``default_breakable_cudagraph_architectures``). The breakable graph wrapper
turns eager-boundary arguments into weak tensor references with
``_C::weak_ref_tensor`` so replay closures do not retain captured graph-pool
allocations. The HCU empty build ships only the throwing Composite fallback,
so the first DeepSeek-V3.2 graph capture fails with::

    RuntimeError: CUDA graph weak references require the vllm_fl._C extension

Register a borrowed-storage CUDA kernel for the missing operator, matching the
AMD V2 runner compatibility layer. This is applied from ``WorkerFL`` before the
V2 runner is constructed.
"""

from __future__ import annotations

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_weak_ref_libraries: list[torch.library.Library] = []


def _weak_ref_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.numel() == 0:
        return tensor

    # The graph pool owns this allocation. Reconstruct a view over a bare
    # pointer without retaining the source storage.
    storage = tensor.untyped_storage()
    construct_storage = getattr(torch._C, "_construct_storage_from_data_pointer", None)
    if not callable(construct_storage):
        raise RuntimeError(
            "Hygon graph weak references require "
            "torch._C._construct_storage_from_data_pointer; disable graph mode"
        )
    borrowed = construct_storage(storage.data_ptr(), tensor.device, storage.nbytes())
    result = torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(
        borrowed, tensor.storage_offset(), tensor.size(), tensor.stride()
    )
    if tensor.is_conj():
        torch._C._set_conj(result, True)
    if tensor.is_neg():
        torch._C._set_neg(result, True)
    return result


def _register_weak_ref_cuda_kernel() -> None:
    if _weak_ref_libraries:
        return
    if torch._C._dispatch_has_kernel_for_dispatch_key("_C::weak_ref_tensor", "CUDA"):
        return
    library = torch.library.Library("_C", "IMPL", "CUDA")
    library.impl("weak_ref_tensor", _weak_ref_tensor)
    # A torch.library registration lives as long as its Library object.
    _weak_ref_libraries.append(library)


def install_v2_runner_compat() -> None:
    """Prepare the Hygon worker before constructing the native V2 runner."""
    _register_weak_ref_cuda_kernel()
    logger.info("Hygon V2 graph weak references use a borrowed-storage CUDA kernel")
