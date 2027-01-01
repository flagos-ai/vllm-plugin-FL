# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Connect native sparse-indexer calls to the selected logits providers."""

import importlib
import inspect
import sys
from contextlib import ExitStack

import torch

from vllm_fl.dispatch import CachedOp

_mqa = CachedOp("fp8_fp4_mqa_logits")
_paged_mqa = CachedOp("paged_mqa_logits")
_topk_prefill = CachedOp("indexer_topk_prefill")
_topk_decode = CachedOp("indexer_topk_decode")
_gather = CachedOp("cp_gather_indexer_k_quant_cache")
_topk_library = None
_cache_library = None


def fp8_fp4_mqa_logits(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, clean_logits=True):
    return _mqa(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, clean_logits)


def fp8_fp4_paged_mqa_logits(
    q,
    kv_cache,
    weights,
    context_lens,
    block_tables,
    schedule_metadata,
    max_model_len,
    clean_logits=False,
    indices=None,
):
    if indices is not None:
        raise NotImplementedError("MetaX paged logits require expanded per-row tables")
    return _paged_mqa(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
        clean_logits,
    )


def install():
    global _topk_library, _cache_library

    from ..impl.attention.ops._kernel_utils import has_cuda_or_composite_kernel

    module = importlib.import_module("vllm.utils.deep_gemm")
    pairs = (
        ("fp8_fp4_mqa_logits", fp8_fp4_mqa_logits, 6),
        ("fp8_fp4_paged_mqa_logits", fp8_fp4_paged_mqa_logits, 9),
    )
    for name, _, nargs in pairs:
        inspect.signature(getattr(module, name)).bind(*([None] * nargs))
    with ExitStack() as rollback:
        for name, replacement, _ in pairs:
            original = getattr(module, name)
            for loaded_name, owner in list(sys.modules.items()):
                if (
                    loaded_name.startswith("vllm.")
                    and owner is not None
                    and vars(owner).get(name) is original
                ):
                    rollback.callback(setattr, owner, name, original)
                    setattr(owner, name, replacement)
        topk_library = _topk_library
        cache_library = _cache_library
        if topk_library is None:
            library = torch.library.Library("_C", "IMPL")
            rollback.callback(library._destroy)
            for name, function in (
                ("top_k_per_row_prefill", _topk_prefill),
                ("top_k_per_row_decode", _topk_decode),
            ):
                if not has_cuda_or_composite_kernel(f"_C::{name}"):
                    library.impl(name, function, "CUDA")
            topk_library = library
        if cache_library is None:
            library = torch.library.Library("_C_cache_ops", "IMPL")
            rollback.callback(library._destroy)
            name = "cp_gather_indexer_k_quant_cache"
            if not has_cuda_or_composite_kernel(f"_C_cache_ops::{name}"):
                library.impl(name, _gather, "CUDA")
            cache_library = library
        _topk_library = topk_library
        _cache_library = cache_library
        rollback.pop_all()
