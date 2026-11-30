# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BAAI. All rights reserved.
"""flash-attn calls that write straight into vLLM's attention output buffer.

``flash_attn_with_kvcache`` / ``flash_attn_varlen_func`` allocate their result and the MetaX
backend then copies it into ``output`` (one extra kernel and 2x the output bytes per layer and
step). flash-attn's C entry points take an ``out`` tensor that the Python wrappers leave as
None; these helpers make the same calls as the wrappers with ``out`` set to the destination
slice. Same kernels and arguments, so the values are bit-identical.
VLLM_FL_METAX_ATTN_DIRECT_OUT=0 restores the wrapper + copy path.
"""

import os

import torch

ATTN_DIRECT_OUT = os.environ.get("VLLM_FL_METAX_ATTN_DIRECT_OUT", "1").lower() not in ("0", "false")

if ATTN_DIRECT_OUT:
    import flash_attn_2_cuda as _fa


def _maybe_contiguous(x):
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


def kvcache_into(out, q, k_cache, v_cache, *, block_table, cache_seqlens, softmax_scale, causal,
                 window_size, alibi_slopes, softcap, s_aux):
    """flash_attn_with_kvcache(q, k_cache, v_cache, ...) written into ``out`` (q's shape)."""
    q, k_cache, v_cache = (_maybe_contiguous(t) for t in (q, k_cache, v_cache))
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    if window_size is None:
        window_size = (-1, -1)
    b, sq, nh, d = q.shape
    nhk = k_cache.shape[-2]
    out_arg = out
    if sq == 1 and nh > nhk and window_size[0] < 0 and window_size[1] < 0 and d % 8 == 0 \
            and alibi_slopes is None:
        # GQA decode: fwd_kvcache runs q as [b, nh // nhk, nhk, d] (seqlen_q <-> head groups
        # swapped) and checks out in that shape; this strided view covers the same memory.
        out_arg = out.view(b, nhk, nh // nhk, d).transpose(1, 2)
    res, _ = _fa.fwd_kvcache(
        q, k_cache, v_cache, None, None, _maybe_contiguous(cache_seqlens), None, None, None, None,
        _maybe_contiguous(block_table), alibi_slopes, out_arg, softmax_scale, causal,
        window_size[0], window_size[1], softcap, True, 0, s_aux,
    )
    if res.data_ptr() != out.data_ptr():  # the kernel used its own buffer
        out.copy_(res.view(out.shape))
    return out


def varlen_into(out, q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                softmax_scale, causal, window_size, alibi_slopes, softcap, block_table, s_aux):
    """flash_attn_varlen_func(q, k, v, ...) (forward only) written into ``out`` (q's shape)."""
    q, k, v = (_maybe_contiguous(t) for t in (q, k, v))
    out = out.view(q.shape)
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    if window_size is None:
        window_size = (-1, -1)
    # max_seqlen_q == 1 with GQA makes varlen_fwd regroup q internally; keep its own buffer then
    out_arg = None if max_seqlen_q == 1 and q.shape[-2] != k.shape[-2] else out
    res = _fa.varlen_fwd(
        q, k, v, out_arg, cu_seqlens_q, cu_seqlens_k, None, None, block_table, alibi_slopes,
        max_seqlen_q, max_seqlen_k, 0.0, softmax_scale, False, causal, window_size[0],
        window_size[1], softcap, False, None, s_aux, False,
    )[0]
    if res.data_ptr() != out.data_ptr():
        out.copy_(res.view(out.shape))
    return out
