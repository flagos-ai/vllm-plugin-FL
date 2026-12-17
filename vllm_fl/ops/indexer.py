# Copyright (c) 2026 BAAI. All rights reserved.

"""FP8 indexer quantization through the selected provider."""

from functools import cache

import torch

from vllm_fl.dispatch import BackendImplKind, OpImpl, OpManager, get_default_manager
from vllm_fl.dispatch.backends.flaggems.impl.sparse_mla import get_operator
from vllm_fl.dispatch.backends.reference.register_ops import register_reference_ops
from vllm_fl.utils import use_flaggems_op


@cache
def get_sparse_manager():
    """Resolve the GLM empty-extension ABI under the active dispatch policy."""
    shared = get_default_manager()
    shared.ensure_initialized()
    manager = OpManager(register_builtins=False)
    names = (
        "per_token_group_quant_fp8",
        "indexer_k_quant_and_cache",
        "cp_gather_indexer_k_quant_cache",
        "fp8_fp4_mqa_logits",
        "fp8_fp4_paged_mqa_logits",
        "top_k_per_row_prefill",
        "top_k_per_row_decode",
        "concat_mla_q",
        "concat_and_cache_mla",
        "flash_mla_sparse_fwd",
        "compute_global_topk_indices_and_lens",
    )
    register_reference_ops(manager.registry, names)
    for name in names:
        manager.registry.register_many(
            [
                impl
                for impl in shared.registry.get_implementations(name)
                if impl.kind == BackendImplKind.VENDOR
            ]
        )
        if use_flaggems_op(name):
            fn = get_operator(name)
            if callable(fn):
                manager.registry.register_impl(
                    OpImpl(name, "default.flagos", BackendImplKind.DEFAULT, fn)
                )
    return manager


@torch.library.custom_op("vllm_fl::indexer_quant_fp8", mutates_args=())
def quant_fp8(
    x: torch.Tensor, group_size: int, eps: float, ue8m0: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    return get_sparse_manager().call(
        "per_token_group_quant_fp8", x, group_size, eps=eps, use_ue8m0=ue8m0
    )


@quant_fp8.register_fake
def quant_fp8_fake(x, group_size, eps, ue8m0):
    return (
        torch.empty_like(x, dtype=torch.float8_e4m3fn),
        torch.empty(
            (*x.shape[:-1], x.shape[-1] // group_size),
            device=x.device,
            dtype=torch.float32,
        ),
    )
