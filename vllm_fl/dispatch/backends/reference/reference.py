# Copyright (c) 2026 BAAI. All rights reserved.

"""
Reference backend implementation using PyTorch.

This backend provides reference operator implementations using native PyTorch
operations. These implementations are always available when PyTorch is installed
and serve as fallback implementations.
"""

from __future__ import annotations

import torch

from vllm_fl.dispatch.backends.base import Backend


class ReferenceBackend(Backend):
    """
    Reference backend for operator implementations.

    This backend uses native PyTorch operations to provide reference
    implementations that are always available as fallbacks.
    """

    _available: bool | None = None

    @property
    def name(self) -> str:
        return "reference"

    def is_available(self) -> bool:
        """Check if PyTorch is available."""
        if ReferenceBackend._available is None:
            try:
                import torch  # noqa: F401

                ReferenceBackend._available = True
            except ImportError:
                ReferenceBackend._available = False
        return ReferenceBackend._available

    # ==================== Operator Implementations ====================

    def per_token_group_quant_fp8(self, x, group_size, eps=1e-10, *, use_ue8m0=False):
        """Return FP8 values and a scale per token and quantization group."""
        from .impl.indexer import per_token_group_quant_fp8

        return per_token_group_quant_fp8(x, group_size, eps, use_ue8m0)

    def indexer_k_quant_and_cache(self, k, kv_cache, slot_mapping, quant_block_size, scale_fmt):
        """Write quantized indexer keys and their scales to the mapped cache slots."""
        from .impl.indexer import indexer_k_quant_and_cache

        return indexer_k_quant_and_cache(k, kv_cache, slot_mapping, quant_block_size, scale_fmt)

    def cp_gather_indexer_k_quant_cache(self, cache, output, scales, block_table, cu_seq_lens):
        """Gather cached indexer keys and scales in request order."""
        from .impl.indexer import cp_gather_indexer_k_quant_cache

        return cp_gather_indexer_k_quant_cache(cache, output, scales, block_table, cu_seq_lens)

    def fp8_fp4_mqa_logits(self, q, kv, weights, starts, ends, clean_logits=True):
        """Compute FP8 indexer scores over the key range for each prefill row."""
        from .impl.indexer import fp8_fp4_mqa_logits

        return fp8_fp4_mqa_logits(q, kv, weights, starts, ends, clean_logits)

    def fp8_fp4_paged_mqa_logits(
        self, q, cache, weights, context_lens, block_tables, schedule_metadata, max_model_len, clean_logits=False
    ):
        """Compute FP8 indexer scores from the paged key cache for decode."""
        from .impl.indexer import fp8_fp4_paged_mqa_logits

        return fp8_fp4_paged_mqa_logits(
            q, cache, weights, context_lens, block_tables, schedule_metadata, max_model_len, clean_logits
        )

    def top_k_per_row_prefill(self, logits, starts, ends, indices, num_rows, stride0, stride1, top_k):
        """Write request-local top-k indices for each prefill row."""
        from .impl.mla_ops import top_k_per_row_prefill

        return top_k_per_row_prefill(logits, starts, ends, indices, num_rows, stride0, stride1, top_k)

    def top_k_per_row_decode(self, logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k):
        """Write top-k indices within the causal length of each decode row."""
        from .impl.mla_ops import top_k_per_row_decode

        return top_k_per_row_decode(logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k)

    def concat_mla_q(self, nope, rope, output):
        """Write the concatenated non-rotary and rotary query components to output."""
        from .impl.mla_ops import concat_mla_q

        return concat_mla_q(nope, rope, output)

    def concat_and_cache_mla(self, kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale):
        """Write the latent KV and rotary key components to the mapped cache slots."""
        from .impl.mla_ops import concat_and_cache_mla

        return concat_and_cache_mla(kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale)

    def flash_mla_sparse_fwd(self, q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None):
        """Return sparse attention output, row maxima and log-sum-exp values."""
        from .impl.mla_ops import flash_mla_sparse_fwd

        return flash_mla_sparse_fwd(q, kv, indices, sm_scale, d_v, attn_sink, topk_length)

    def compute_global_topk_indices_and_lens(self, topk_indices, token_to_req_indices, block_table, block_size):
        """Map request-local indices to cache slots and count valid entries per row."""
        from .impl.mla_ops import compute_global_topk_indices_and_lens

        return compute_global_topk_indices_and_lens(topk_indices, token_to_req_indices, block_table, block_size)

    def fused_moe_wna16(
        self,
        A,
        B,
        C,
        B_scale,
        B_zp,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        top_k,
        config,
        compute_type,
        use_int8_w8a16,
        use_int4_w4a16,
        block_shape,
    ):
        """Multiply routed activations by packed symmetric INT4 expert weights.

        Args:
            A: Input activations shaped [tokens, K].
            B: Packed expert weights shaped [experts, N, K // 2].
            C: Output buffer for routed products.
            B_scale: Per-expert, per-group weight scales.
            B_zp: Optional packed zero points. Symmetric INT4 requires None.
            topk_weights: Optional weights for each token-to-expert route.
            sorted_token_ids: Route indices sorted and padded by expert.
            expert_ids: Expert index for each block.
            num_tokens_post_padded: Number of routes after padding.
            mul_routed_weight: Whether to multiply by the routing weights.
            top_k: Number of routes per input row.
            config: Kernel configuration containing BLOCK_SIZE_M.
            compute_type: Compute dtype supplied by the dispatcher.
            use_int8_w8a16: Whether weights use INT8 packing.
            use_int4_w4a16: Whether weights use INT4 packing.
            block_shape: Weight quantization block shape, including the K group size.

        Returns:
            None. The operator writes the routed products into the output buffer.
        """
        from .impl.quantization import fused_moe_wna16_torch

        return fused_moe_wna16_torch(
            A,
            B,
            C,
            B_scale,
            B_zp,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            mul_routed_weight,
            top_k,
            config,
            compute_type,
            use_int8_w8a16,
            use_int4_w4a16,
            block_shape,
        )

    def dynamic_per_token_quant_int8(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from .impl.quantization import dynamic_per_token_quant_int8_torch

        return dynamic_per_token_quant_int8_torch(x)

    def silu_and_mul(self, obj, x: torch.Tensor) -> torch.Tensor:
        """
        SiLU activation followed by element-wise multiplication.

        Args:
            obj: The calling obj (for interface consistency)
            x: Input tensor of shape [..., 2*d]

        Returns:
            Output tensor of shape [..., d]
        """
        from .impl.activation import silu_and_mul_torch

        return silu_and_mul_torch(obj, x)

    def silu_and_mul_with_clamp(self, obj, x: torch.Tensor) -> torch.Tensor:
        from .impl.activation import silu_and_mul_with_clamp_torch

        return silu_and_mul_with_clamp_torch(obj, x)

    def gelu_and_mul(self, obj, x: torch.Tensor) -> torch.Tensor:
        """
        GELU activation followed by element-wise multiplication.

        Args:
            obj: The calling obj (for interface consistency)
            x: Input tensor of shape [..., 2*d]

        Returns:
            Output tensor of shape [..., d]
        """
        from .impl.activation import gelu_and_mul_torch

        return gelu_and_mul_torch(obj, x)

    def rms_norm(
        self,
        obj,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        RMS normalization.

        Args:
            obj: The calling obj (e.g., RMSNorm layer)
            x: Input tensor
            residual: Optional residual tensor

        Returns:
            Normalized tensor, or tuple of (normalized, residual) if residual is provided
        """
        from .impl.normalization import rms_norm_torch

        return rms_norm_torch(obj, x, residual)

    def rotary_embedding(
        self,
        obj,
        query: torch.Tensor,
        key: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_interleaved: bool = False,
        inplace: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply rotary position embedding.

        Args:
            obj: The calling obj (for interface consistency)
            query: Query tensor
            key: Key tensor
            cos: Cosine cache
            sin: Sine cache
            position_ids: Position indices
            rotary_interleaved: Whether to use interleaved rotary
            inplace: Whether to modify tensors in-place (ignored in reference impl)

        Returns:
            Tuple of (embedded_query, embedded_key)
        """
        from .impl.rotary import rotary_embedding_torch

        return rotary_embedding_torch(
            obj,
            query,
            key,
            cos,
            sin,
            position_ids,
            rotary_interleaved=rotary_interleaved,
            inplace=inplace,
        )

    def apply_rotary_emb(
        self, obj, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        from .impl.rotary import apply_rotary_emb_torch

        return apply_rotary_emb_torch(obj, x, cos, sin)

    def attention_backend(self, use_mla: bool = False, use_sparse: bool = False) -> str:
        """
        Get the attention backend class path for reference (vLLM native).

        This method returns the vLLM native flash attention backend path,
        which serves as a fallback implementation.

        Args:
            use_mla: Whether to use Multi-head Latent Attention (MLA)
            use_sparse: Whether to use Deepseek Sparse Attention (DSA)

        Returns:
            Fully qualified class path string (vLLM native backend)
        """
        # Return vLLM's native flash attention backend as reference
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        if use_mla:
            # vLLM native MLA backend
            if use_sparse:
                return AttentionBackendEnum.FLASHMLA_SPARSE.get_path()
            return AttentionBackendEnum.FLASHMLA.get_path()
        return AttentionBackendEnum.FLASH_ATTN.get_path()

    def invoke_fused_moe_triton_kernel(
        self,
        A,
        B,
        C,
        A_scale,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        top_k,
        config,
        compute_type,
        use_fp8_w8a8,
        use_int8_w8a8,
        use_int8_w8a16,
        use_int4_w4a16,
        per_channel_quant,
        block_shape=None,
        B_bias=None,
    ):
        """Keep the dispatch signature and evaluate routed products in PyTorch."""
        from .impl.fused_moe import fused_moe_torch

        fused_moe_torch(
            A,
            B,
            C,
            A_scale,
            B_scale,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            mul_routed_weight,
            top_k,
            config,
            compute_type,
            use_fp8_w8a8,
            use_int8_w8a8,
            use_int8_w8a16,
            use_int4_w4a16,
            per_channel_quant,
            block_shape=block_shape,
            B_bias=B_bias,
        )

    def moe_align_block_size(
        self,
        topk_ids,
        block_size,
        num_experts,
        expert_map=None,
        pad_sorted_ids=False,
        ignore_invalid_experts=False,
    ):
        """
        Group routed tokens into padded blocks for each expert.

        Args:
            topk_ids: Selected expert indices per token.
            block_size: Number of routes per block.
            num_experts: Total number of experts.
            expert_map: Optional mapping from global to local expert indices.
            pad_sorted_ids: Whether to round the output capacity up to a whole block.
            ignore_invalid_experts: Whether to exclude nonlocal experts before alignment.

        Returns:
            Sorted token IDs, expert IDs per block and padded token count.
        """
        from .impl.fused_moe import moe_align_block_size_torch

        return moe_align_block_size_torch(
            topk_ids,
            block_size,
            num_experts,
            expert_map,
            pad_sorted_ids,
            ignore_invalid_experts,
        )

    def moe_sum(self, inp, out):
        """
        Sum the expert contributions for each token.

        Args:
            inp: Expert outputs shaped [tokens, top_k, hidden_size].
            out: Destination tensor shaped [tokens, hidden_size].

        Returns:
            None. The reduction is written into out.
        """
        from .impl.fused_moe import moe_sum_torch

        return moe_sum_torch(inp, out)

    def topk_softmax(
        self,
        weights,
        indices,
        token_expert_indices,
        logits,
        renormalize=False,
    ):
        """
        Select the highest-probability experts for each token.

        Args:
            weights: Output buffer for selected probabilities.
            indices: Output buffer for selected expert indices.
            token_expert_indices: Output buffer for flattened route indices.
            logits: Unnormalized router scores.
            renormalize: Whether to normalize the selected weights to sum to one.

        Returns:
            Top-k weights and expert indices, also written to the supplied buffers.
        """
        from .impl.fused_moe import topk_softmax_torch

        return topk_softmax_torch(
            weights,
            indices,
            token_expert_indices,
            logits,
            renormalize,
        )

    def grouped_topk(
        self,
        scores,
        n_group,
        topk_group,
        topk,
        renormalize,
        routed_scaling_factor,
        bias,
        scoring_func=0,
    ):
        """
        Select experts from the highest-scoring expert groups.

        Args:
            scores: Router scores for each expert.
            n_group: Number of expert groups.
            topk_group: Number of groups to select.
            topk: Number of experts to select.
            renormalize: Whether to normalize the selected weights to sum to one.
            routed_scaling_factor: Multiplier applied to the selected weights.
            bias: Optional correction bias for expert selection.
            scoring_func: Zero for precomputed scores, nonzero for sigmoid logits.

        Returns:
            Selected expert weights and indices.
        """
        from .impl.fused_moe import grouped_topk_torch

        return grouped_topk_torch(
            scores,
            n_group,
            topk_group,
            topk,
            renormalize,
            routed_scaling_factor,
            bias,
            scoring_func,
        )
