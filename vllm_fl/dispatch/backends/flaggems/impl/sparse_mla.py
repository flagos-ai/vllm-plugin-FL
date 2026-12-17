# SPDX-License-Identifier: Apache-2.0
"""FlagGems operators for the shared GLM sparse indexer ABI."""

from functools import partial, wraps

from vllm_fl.dispatch.capabilities import (
    get_flaggems_operator,
    get_flaggems_vllm_operator,
)


def top_k_per_row_prefill_flaggems(
    kernel, logits, row_starts, row_ends, indices, num_rows, stride0, stride1, top_k
):
    return kernel(
        logits[:num_rows],
        row_starts[:num_rows],
        row_ends[:num_rows],
        indices[:num_rows],
        num_rows,
        stride0,
        stride1,
        top_k,
    )


def top_k_per_row_decode_flaggems(
    kernel, logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k
):
    # MTP supplies an explicit causal length for each speculative row.
    if seq_lens.ndim == 2:
        seq_lens = seq_lens.reshape(-1)
        next_n = 1
    return kernel(logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k)


def concat_and_cache_mla_flaggems(
    kernel, kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale
):
    if kv_cache_dtype == "bfloat16":
        kv_cache_dtype = "auto"
    return kernel(kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale)


def flash_mla_sparse_fwd_flaggems(
    kernel, q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None
):
    from flag_gems import constant_pad_nd

    # The FlagGems kernel accepts 64 or 128 Q heads per invocation.
    heads = q.shape[1]
    if heads in (64, 128):
        return kernel(q, kv, indices, sm_scale, d_v, attn_sink, topk_length)
    if heads > 128:
        raise NotImplementedError("FlagGems sparse MLA supports up to 128 heads")
    padding = (64 if heads < 64 else 128) - heads
    q = constant_pad_nd(q, (0, 0, 0, padding))
    if attn_sink is not None:
        attn_sink = constant_pad_nd(attn_sink, (0, padding))
    out, maximum, lse = kernel(q, kv, indices, sm_scale, d_v, attn_sink, topk_length)
    return out[:, :heads], maximum[:, :heads], lse[:, :heads]


def get_operator(name):
    if name == "top_k_per_row_prefill":
        from flag_gems import fused

        kernel = getattr(fused, name, None)
        if callable(kernel):
            return partial(top_k_per_row_prefill_flaggems, kernel)
        return None
    adapters = {
        "top_k_per_row_decode": top_k_per_row_decode_flaggems,
        "concat_and_cache_mla": concat_and_cache_mla_flaggems,
        "flash_mla_sparse_fwd": flash_mla_sparse_fwd_flaggems,
    }
    if name in adapters:
        provider = get_flaggems_operator(name) or get_flaggems_vllm_operator(name)
        return partial(adapters[name], provider) if callable(provider) else None
    if name == "per_token_group_quant_fp8":
        import flag_gems

        fn = getattr(flag_gems, name, None)
        if not callable(fn):
            return None

        @wraps(fn)
        def quantize(x, group_size, *, use_ue8m0, eps=1e-10):
            return fn(x, group_size, eps=eps, scale_ue8m0=use_ue8m0)

        return quantize
    if name == "fp8_fp4_paged_mqa_logits":
        return get_flaggems_vllm_operator("fp8_fp4_paged_mqa_logits_graph")
    return get_flaggems_vllm_operator(name) or get_flaggems_operator(name)
