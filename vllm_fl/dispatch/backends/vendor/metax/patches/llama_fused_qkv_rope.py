# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BAAI. All rights reserved.

# Fuse the QKV-projection epilogue of Llama-style attention on MetaX.
#
# The traced layer runs qkv_proj as an external GEMM, then split + RoPE(q) + RoPE(k) as
# separate kernels (plus a split-K reduce at decode sizes). LlamaAttention.forward is
# patched to call torch.ops.vllm.fl_qkv_rope, which does the GEMM and one fused
# "reduce + RoPE + split" epilogue (bit-identical q/k/v, see impl/fused_decode.py).
# Only plain, unquantized, single-rank, neox full-rotary attention takes this path;
# everything else runs the original forward. VLLM_FL_METAX_FUSED_QKV_ROPE=0 disables it.

import os

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.model_executor.models import llama as _llama

from vllm_fl.dispatch.backends.vendor.metax.impl.fused_decode import register_fused_decode_ops

_ENABLED = os.environ.get("VLLM_FL_METAX_FUSED_QKV_ROPE", "1").lower() not in ("0", "false")
_orig_forward = _llama.LlamaAttention.forward


_orig_init = _llama.LlamaAttention.__init__

try:
    from vllm_fl.ops.rotary_embedding import RotaryEmbeddingFL

    _PLAIN_ROPE_TYPES = (RotaryEmbedding, RotaryEmbeddingFL)
except ImportError:  # pragma: no cover
    _PLAIN_ROPE_TYPES = (RotaryEmbedding,)
logger = init_logger(__name__)


def _fusion_conditions(attn) -> dict:
    rope = attn.rotary_emb
    qkv = attn.qkv_proj
    return {
        # vllm_fl registers RotaryEmbeddingFL as the OOT RotaryEmbedding; same cache and math
        "plain_rope": type(rope) in _PLAIN_ROPE_TYPES,
        "neox": bool(getattr(rope, "is_neox_style", False)),
        "full_rotary": getattr(rope, "rotary_dim", None) == getattr(rope, "head_size", None) == attn.head_dim,
        "even_head_dim": attn.head_dim % 2 == 0,
        "unquantized": isinstance(getattr(qkv, "quant_method", None), UnquantizedLinearMethod),
        "no_bias": getattr(qkv, "bias", None) is None,
        "single_rank": getattr(qkv, "tp_size", 1) == 1,
        "q_size": attn.q_size == attn.num_heads * attn.head_dim,
        "kv_size": attn.kv_size == attn.num_kv_heads * attn.head_dim,
    }


def _patched_init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    conds = _fusion_conditions(self)
    # evaluated once at construction (outside tracing); forward only reads this flag
    self.fl_fused_qkv_rope = all(conds.values())
    if not self.fl_fused_qkv_rope:
        logger.info_once("MetaX fused qkv/RoPE disabled for LlamaAttention: %s",
                         str(sorted(k for k, v in conds.items() if not v)))
    else:
        logger.info_once("MetaX fused qkv/RoPE enabled for LlamaAttention")


def _fused_forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    if not (self.fl_fused_qkv_rope and hidden_states.dim() == 2
            and hidden_states.dtype in (torch.float16, torch.bfloat16)):
        return _orig_forward(self, positions, hidden_states)
    cos_sin_cache = self.rotary_emb._match_cos_sin_cache_dtype(hidden_states)
    q, k, v = torch.ops.vllm.fl_qkv_rope(
        hidden_states, self.qkv_proj.weight, positions.flatten(), cos_sin_cache,
        self.num_heads, self.num_kv_heads, self.head_dim,
    )
    attn_output = self.attn(q, k, v)
    output, _ = self.o_proj(attn_output)
    return output


if _ENABLED:
    register_fused_decode_ops()
    _llama.LlamaAttention.__init__ = _patched_init
    _llama.LlamaAttention.forward = _fused_forward
