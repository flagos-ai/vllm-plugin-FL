# SPDX-License-Identifier: Apache-2.0
# Iluvatar attention dispatch for vLLM's TritonAttentionBackend.
#
# On BI-V150 the unified attention kernel is far from the hardware: decode reaches ~27% of
# the measured copy bandwidth, prefill ~3.4 TFLOPS (BLOCK_M = 16 query rows per program
# for GQA 8:1, i.e. two query tokens per program). Attention is ~75% of both decode and
# prefill steps. This module
#   * asks the metadata builder to reorder each batch decode-first (vLLM's
#     reorder_batch_threshold mechanism) and records the number of leading decode requests
#     on the step's query_start_loc tensor (computed from host-side lengths, no sync);
#   * routes pure-decode calls (max_seqlen_q == 1) to the decode kernel (decode_attn.py);
#   * routes mixed / prefill calls to split_attention (prefill_attn.py): decode rows to the
#     decode kernel, the rest to the unified kernel launched with large query tiles.
# Only plain layers take these paths (no alibi, sinks, softcap, sliding window, quantized
# KV, output scale, prefix-LM, chunked lookback, tensor descriptors); everything else runs
# the original kernel. VLLM_FL_ILUVATAR_DECODE_ATTN=0 / VLLM_FL_ILUVATAR_PREFILL_ATTN=0
# disable the two paths; VLLM_FL_ILUVATAR_UA_FIX=0 keeps vLLM's original kernel (ua_fixed.py).

import os

import vllm.v1.attention.backends.triton_attn as _triton_attn
from vllm.logger import init_logger
from vllm.v1.attention.backends.utils import split_decodes_and_prefills

logger = init_logger(__name__)


def _env_on(name: str) -> bool:
    return os.environ.get(name, "1").lower() not in ("0", "false")


_DECODE = _env_on("VLLM_FL_ILUVATAR_DECODE_ATTN")
_PREFILL = _env_on("VLLM_FL_ILUVATAR_PREFILL_ATTN")
_UA_FIX = _env_on("VLLM_FL_ILUVATAR_UA_FIX")
_orig_unified_attention = _triton_attn.unified_attention
_Builder = _triton_attn.TritonAttentionMetadataBuilder
_orig_builder_init = _Builder.__init__
_orig_build = _Builder.build
_NUM_DECODES_ATTR = "_fl_num_decodes"
_PREFILL_BOUND_ATTR = "_fl_prefill_context_bound"


def _plain(q, k, causal, window_size, softcap, kw) -> bool:
    if not isinstance(causal, bool) or not causal:
        return False
    if softcap not in (None, 0, 0.0) or tuple(window_size) not in ((-1, -1), (-1, 0)):
        return False
    # q/k/v descales are passed for every layer, but with an unquantized KV cache of the
    # query dtype (checked below) vLLM's kernel never reads them (only for fp8 KV)
    for name in ("alibi_slopes", "output_scale", "qq_bias", "sinks", "mm_prefix_range",
                 "k_scale_cache", "v_scale_cache"):
        if kw.get(name) is not None:
            return False
    if kw.get("use_td", False) or kw.get("chunk_lookback", -1) != -1 or kw.get("use_alibi_sqrt", False):
        return False
    mode = kw.get("kv_quant_mode")
    if mode is not None and getattr(mode, "name", "NONE") != "NONE":
        return False
    if k.dtype != q.dtype or q.dtype.itemsize != 2 or q.shape[-1] not in (64, 128):
        return False
    return q.shape[1] % k.shape[2] == 0


def _unified_attention_ilu(q, k, v, out, cu_seqlens_q, max_seqlen_q, seqused_k, max_seqlen_k,
                           softmax_scale, causal, window_size, block_table, softcap, q_descale,
                           k_descale, v_descale, *args, **kwargs):
    if not args and _plain(q, k, causal, window_size, softcap, kwargs):
        if max_seqlen_q == 1 and _DECODE:
            from vllm_fl.dispatch.backends.vendor.iluvatar.impl.attention.decode_attn import (
                decode_attention_auto)
            logger.info_once("Iluvatar attention: decode kernel in use")
            return decode_attention_auto(q, k, v, block_table, seqused_k, out, softmax_scale)
        if max_seqlen_q > 1 and _PREFILL:
            from vllm_fl.dispatch.backends.vendor.iluvatar.impl.attention.prefill_attn import (
                split_attention)
            nd = getattr(cu_seqlens_q, _NUM_DECODES_ATTR, 0) if _DECODE else 0
            logger.info_once("Iluvatar attention: split prefill/decode path in use")
            return split_attention(q, k, v, out, cu_seqlens_q, seqused_k, block_table,
                                   softmax_scale, nd, q_descale, k_descale, v_descale,
                                   context_bound=getattr(cu_seqlens_q, _PREFILL_BOUND_ATTR, max_seqlen_k))
    return _orig_unified_attention(q, k, v, out, cu_seqlens_q, max_seqlen_q, seqused_k,
                                   max_seqlen_k, softmax_scale, causal, window_size, block_table,
                                   softcap, q_descale, k_descale, v_descale, *args, **kwargs)


def _builder_init(self, *args, **kwargs):
    _orig_builder_init(self, *args, **kwargs)
    # decode requests first in every batch, so split_attention can hand them to the
    # decode kernel (same mechanism the FlashInfer / MLA backends use)
    self._init_reorder_batch_threshold(1)


def _build(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
    md = _orig_build(self, common_prefix_len, common_attn_metadata, *args, **kwargs)
    if md.max_query_len > 1:
        nd, _, nd_tokens, _ = split_decodes_and_prefills(common_attn_metadata, decode_threshold=1)
        # host ints only (query_start_loc_cpu); read back in _unified_attention_ilu
        split_nd = nd if nd_tokens == nd else 0
        setattr(md.query_start_loc, _NUM_DECODES_ATTR, split_nd)
        from .qkv_stage import prefill_context_bound
        bound = prefill_context_bound(common_attn_metadata, split_nd if _DECODE else 0)
        setattr(md.query_start_loc, _PREFILL_BOUND_ATTR, bound)
    return md


def _apply_ua_fix():
    """vLLM's kernel_unified_attention with L initialised to 0 (ua_fixed.py): on BI-V150 the
    original leaves an extra +1 in every row's softmax denominator for KV tiles > 16."""
    from vllm.v1.attention.ops import triton_unified_attention as _ua

    from vllm_fl.dispatch.backends.vendor.iluvatar.impl.attention.ua_fixed import load_fixed_kernel
    if getattr(_ua.kernel_unified_attention, "_fl_l0_fixed", False):
        return
    kern = load_fixed_kernel()
    if kern is not None:
        kern._fl_l0_fixed = True
        _ua.kernel_unified_attention = kern  # used by vLLM's launcher and prefill_attention
        logger.info("Iluvatar attention: unified attention kernel with L0 init in use")


def apply():
    if _UA_FIX:
        try:
            _apply_ua_fix()
        except Exception as e:  # noqa: BLE001
            logger.warning("Iluvatar attention: L0 fix not applied: %s", e)
    if _triton_attn.unified_attention is not _orig_unified_attention:
        return
    if not (_DECODE or _PREFILL):
        return
    _triton_attn.unified_attention = _unified_attention_ilu
    if _DECODE and _PREFILL:
        _Builder.__init__ = _builder_init
        _Builder.build = _build
    logger.info("Iluvatar attention dispatch enabled (decode=%s, prefill=%s)", _DECODE, _PREFILL)
