# Copyright (c) 2026 BAAI. All rights reserved.

"""Hygon HCU kernels for the DeepSeek-V3.2 DSA sparse attention indexer.

vLLM 0.32 implements ``SparseAttnIndexer`` for CUDA (DeepGEMM), ROCm (AITER),
XPU and CPU only; ``forward_native`` raises ``NotImplementedError`` everywhere
else. HCU reports ``device_type == "cuda"`` while matching none of those
platform predicates, so the first forward of a DeepSeek-V3.2 layer aborts even
though the FlagOS image ships the Triton kernels the indexer needs.

``flaggems_vllm.ops`` provides every kernel of the CUDA path with the same
contract (``fp8_fp4_mqa_logits``, ``fp8_fp4_paged_mqa_logits``,
``indexer_k_quant_and_cache``, ``cp_gather_indexer_k_quant_cache`` and
``top_k_per_row_{prefill,decode}``). This module routes ``forward_native`` to
the CUDA body and rebinds those six call sites, so the upstream forward is
reused as-is: metadata handling, prefill chunking, DCP/PCP plumbing and the
top-k backend selection all stay upstream code.

Decode needs one more detour: ``fp8_fp4_paged_mqa_logits`` bitcasts the uint8
pages to ``float8e4nv`` before ``tl.dot``, which the HCU Triton backend cannot
lower (``Unsupported conversion from 'f8E4M3FN' to 'f32'``). FlagGems ships a
second paged kernel, ``paged_mqa_logits``, that reads the same interleaved page
layout and decodes E4M3FN to bf16 on non-NVIDIA targets; HCU compiles it and it
matches the reference logits to ~1e-7 relative error, so the adapter prefers it
and only falls back to the fp8 kernel when the page layout is outside its
static-grid contract.

Removal condition: delete this module once vLLM grows a platform-agnostic
indexer path, or once flaggems_vllm registers these ops under ``_C`` and
``_C_cache_ops`` itself so the rebinding is unnecessary.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_INSTALLED = False


def _paged_mqa_logits(
    q,
    kv_cache,
    weights,
    context_lens,
    block_tables,
    schedule_metadata,
    max_model_len,
    clean_logits=False,
    indices=None,
    **kwargs,
):
    """Run FlagGems' HCU-compilable paged MQA kernel for the decode logits.

    ``schedule_metadata`` and ``indices`` only steer DeepGEMM's work
    distribution across SMs; the Triton kernels derive their grid from static
    shapes, so both hints are accepted and dropped.

    ``paged_mqa_logits`` handles the FP8 (no query scale) page layout and
    decodes E4M3FN to bf16 on HCU, where the generic ``fp8_fp4`` kernel fails
    to compile. When the layout falls outside its static-grid contract (FP4
    query scales, unsupported page size) or the caller runs on another vendor,
    the generic kernel stays the fallback.
    """
    del schedule_metadata, indices, kwargs
    from flaggems_vllm.ops import fp8_fp4_paged_mqa_logits, paged_mqa_logits

    if q[1] is None:
        try:
            return paged_mqa_logits(
                q,
                kv_cache,
                weights,
                context_lens,
                block_tables,
                None,
                max_model_len,
                clean_logits=clean_logits,
            )
        except ValueError as exc:
            logger.debug(
                "Falling back to the generic paged MQA kernel: %s", exc
            )

    return fp8_fp4_paged_mqa_logits(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        None,
        max_model_len,
        clean_logits=clean_logits,
    )


def install_dsa_indexer_patches() -> bool:
    """Rebind the DSA indexer kernels to FlagGems' Triton implementations.

    Returns True when the Hygon path is in place and False when FlagGems is
    unavailable, in which case upstream behaviour is left untouched and
    DeepSeek-V3.2 reports the missing platform support as before. Idempotent.
    """
    global _INSTALLED
    if _INSTALLED:
        return True

    try:
        from flaggems_vllm.ops import (
            cp_gather_indexer_k_quant_cache,
            fp8_fp4_mqa_logits,
            fp8_fp4_paged_mqa_logits,  # noqa: F401 - probed by the adapter
            indexer_k_quant_and_cache,
            top_k_per_row_decode,
            top_k_per_row_prefill,
        )
    except ImportError as exc:  # pragma: no cover - image without FlagGems
        logger.warning(
            "FlagGems' DSA indexer kernels are unavailable (%s); the Hygon "
            "sparse attention indexer keeps vLLM's CUDA/ROCm-only paths and "
            "DeepSeek-V3.2 cannot run on this build",
            exc,
        )
        return False

    from vllm import _custom_ops
    from vllm.model_executor.layers import sparse_attn_indexer

    # ``forward_native`` only picks a platform; HCU is not one of its four
    # branches, so reuse the CUDA body and let the kernels below supply the
    # platform implementation.
    indexer_cls = sparse_attn_indexer.SparseAttnIndexer
    indexer_cls.forward_native = indexer_cls.forward_cuda

    # Call sites in the custom op body resolve ``ops.*`` and the two logits
    # helpers through their module globals, so both levels are rebound.
    rebound = {
        "indexer_k_quant_and_cache": indexer_k_quant_and_cache,
        "cp_gather_indexer_k_quant_cache": cp_gather_indexer_k_quant_cache,
        "top_k_per_row_prefill": top_k_per_row_prefill,
        "top_k_per_row_decode": top_k_per_row_decode,
    }
    for name, kernel in rebound.items():
        setattr(_custom_ops, name, kernel)

    sparse_attn_indexer.fp8_fp4_mqa_logits = fp8_fp4_mqa_logits
    sparse_attn_indexer.fp8_fp4_paged_mqa_logits = _paged_mqa_logits

    _INSTALLED = True
    logger.info(
        "Hygon: the DSA sparse attention indexer now runs on FlagGems' Triton "
        "kernels (%s)",
        sorted([*rebound, "fp8_fp4_mqa_logits", "fp8_fp4_paged_mqa_logits"]),
    )
    return True
