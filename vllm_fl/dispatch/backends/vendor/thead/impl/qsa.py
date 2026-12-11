# Copyright (c) 2026 BAAI. All rights reserved.
"""T-Head QSA preparation using the vLLM compressor ring ABI."""


def qsa_prepare(attn, projected_qk, positions, qkv, main_slots, raw, compressed):
    from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import qsa_prepare as prepare

    indexer = attn.indexer
    tokens = raw.num_actual_tokens
    q_width = indexer.index_n_heads * indexer.index_head_dim
    projected_q, raw_keys = projected_qk[:tokens].split(
        (q_width, indexer.index_head_dim), dim=-1
    )
    q = projected_q.new_empty(
        (tokens, indexer.index_n_heads, indexer.index_head_dim),
        dtype=indexer.indexer_dtype,
    )
    state = indexer.raw_key_cache
    mrope_section = getattr(attn.rotary_emb, "mrope_section", None)
    positions = positions[..., :tokens]
    if positions.ndim == 2 and not mrope_section:
        positions = positions[0]
    main_q, gate = prepare(
        projected_q,
        raw_keys,
        positions,
        attn.rotary_emb.cos_sin_cache,
        indexer.q_layernorm.weight,
        indexer.k_layernorm.weight,
        indexer.q_layernorm.variance_epsilon,
        q,
        state.kv_cache,
        raw.slot_mapping,
        raw.block_table,
        raw.query_start_loc,
        raw.logical_positions,
        indexer.compressed_key_cache.kv_cache,
        compressed.slot_mapping,
        compressed.k_work_metadata,
        compress_ratio=indexer.compress_ratio,
        mrope_section=mrope_section,
        rope_pos_offset=(
            state.rope_position_offset if state.cache_rope_positions else None
        ),
        main_qkv=qkv[:tokens],
        main_q_norm_weight=attn.q_norm.weight,
        main_k_norm_weight=attn.k_norm.weight,
        main_eps=attn.q_norm.variance_epsilon,
        main_kv_cache=attn.kv_cache.transpose(1, 2),
        main_slot_mapping=main_slots,
        main_k_scale=attn._k_scale_float,
        main_v_scale=attn._v_scale_float,
    )
    return q, main_q, None, None, gate
