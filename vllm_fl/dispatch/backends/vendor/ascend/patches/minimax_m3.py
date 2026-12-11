# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

"""Install the MiniMax M3 BF16 model hooks in the owning Ascend worker."""

from inspect import signature
from threading import Lock
from types import SimpleNamespace

import torch

from ..impl.minimax_m3_attention import ATTENTION_CALLS

_lock = Lock()
_installed = False
_QK = "fused_minimax_m3_qknorm_rope_kv_insert"


def uses_minimax_m3(model_config):
    text = getattr(model_config, "hf_text_config", None)
    return getattr(text, "model_type", None) == "minimax_m3_text"


def uses_minimax_sparse_cache(config):
    if not uses_minimax_m3(config.model_config) or not config.use_v2_model_runner:
        return False
    sparse = config.model_config.hf_text_config.sparse_attention_config
    return config.model_config.dtype == torch.bfloat16 and bool(
        sparse and any(sparse.get("sparse_attention_freq") or ())
    )


def validate_minimax_config(config):
    if not uses_minimax_m3(config.model_config):
        return
    if getattr(config, "speculative_config", None) is not None:
        raise ValueError("Ascend MiniMax M3 does not support speculative decoding")
    if getattr(config.model_config, "quantization", None) is not None:
        raise ValueError("Ascend MiniMax M3 requires unquantized model weights")
    cache_dtype = config.cache_config.cache_dtype
    if config.model_config.dtype != torch.bfloat16 or cache_dtype not in (
        "auto",
        "bfloat16",
    ):
        raise ValueError("Ascend MiniMax M3 requires BF16 model weights and KV cache")
    if config.attention_config.resolve_indexer_kv_dtype("bf16") != "bf16":
        raise ValueError("Ascend MiniMax M3 requires a BF16 index cache")
    if not config.model_config.enforce_eager:
        raise ValueError("Ascend MiniMax M3 requires eager execution")
    sparse = config.model_config.hf_text_config.sparse_attention_config
    if sparse and sparse["sparse_block_size"] != 128:
        raise ValueError("Ascend MiniMax M3 requires 128-token sparse blocks")


def _apply_replacements(replacements):
    applied = []
    try:
        for owner, name, value in replacements:
            original = getattr(owner, name)
            setattr(owner, name, value)
            applied.append((owner, name, original))
    except BaseException:
        for owner, name, original in reversed(applied):
            setattr(owner, name, original)
        raise


def install_minimax_m3(config):
    if not uses_minimax_m3(config.model_config):
        return
    validate_minimax_config(config)
    if not config.use_v2_model_runner:
        raise ValueError("Ascend MiniMax M3 requires the V2 model runner")

    global _installed
    with _lock:
        if _installed:
            return
        from vllm.models.minimax_m3.common import indexer, sparse_attention
        from vllm.models.minimax_m3.nvidia import model

        from ..impl.minimax_m3_qk import fused_minimax_m3_qknorm_rope_kv_insert
        from vllm_fl.dispatch import resolve_op
        from vllm_fl.models import minimax_m3 as adapter

        upstream = signature(getattr(model.ops, _QK)).parameters.values()
        provider = signature(fused_minimax_m3_qknorm_rope_kv_insert).parameters.values()
        if [p.replace(annotation=p.empty) for p in upstream] != [
            p.replace(annotation=p.empty) for p in provider
        ]:
            raise RuntimeError("Incompatible MiniMax M3 Q/K operator signature")
        replacements = []
        for name, (positional, kw) in ATTENTION_CALLS.items():
            owner = indexer if name.startswith("minimax_m3_index") else sparse_attention
            signature(getattr(owner, name)).bind(
                *([None] * positional), **dict.fromkeys(kw)
            )
            replacements.append((owner, name, resolve_op(name)))
        signature(model.select_main_backend_and_impl_cls).bind(
            topk_blocks=16, kv_cache_dtype="auto", num_kv_heads=1
        )
        signature(model.MiniMAXGemmaRMSNorm.forward).bind(None, None, None)
        replacements.extend(
            [
                (
                    model,
                    "ops",
                    SimpleNamespace(**{_QK: resolve_op(_QK.removeprefix("fused_"))}),
                ),
                (
                    model,
                    "select_main_backend_and_impl_cls",
                    adapter.select_main_backend,
                ),
                (
                    model,
                    "MiniMaxM3SparseAttention",
                    adapter.AscendMiniMaxSparseAttention,
                ),
                (indexer, "MiniMaxM3IndexerCache", adapter.AscendMiniMaxIndexerCache),
                (model.MiniMAXGemmaRMSNorm, "forward", adapter.gemma_norm_forward),
            ]
        )
        _apply_replacements(replacements)
        _installed = True
