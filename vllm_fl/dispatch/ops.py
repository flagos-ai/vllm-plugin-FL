# Copyright (c) 2026 BAAI. All rights reserved.

"""
Backend base interface definitions for vllm-plugin-FL dispatch.

This module defines the abstract base class that all backends must implement.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Union

import torch


class VLLMFLBackendBase(ABC):
    """
    Abstract base class for vllm-plugin-FL operator backends.

    Each backend provides implementations for a set of operators.
    Backends should implement is_available() to indicate whether
    the backend can be used in the current environment.

    All operator methods should be implemented by concrete backend classes.
    Methods that are not supported should raise NotImplementedError.
    """

    @abstractmethod
    def is_available(self) -> bool:
        """
        Check if this backend is available in the current environment.

        Returns:
            True if the backend can be used, False otherwise.
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Get the name of this backend.

        Returns:
            Backend name string.
        """
        pass

    @property
    def vendor(self) -> Optional[str]:
        """
        Get the vendor name for this backend (if applicable).

        Returns:
            Vendor name string, or None for non-vendor backends.
        """
        return None

    # ==================== Quantization Operators ====================

    def fp8_fp4_mqa_logits(
        self, q, kv, weights, cu_seqlen_ks, cu_seqlen_ke, clean_logits=True
    ):
        """Return FP32 weighted ReLU Q[M,H,D] by K[N,D] scores.

        Q is (encoded values, optional MXFP4 scales), KV is (encoded values,
        FP32 per-key scales). FP8 query scales are folded into weights[M,H].
        Each row is valid only in [cu_seqlen_ks, cu_seqlen_ke). With
        clean_logits=True, invalid columns must be negative infinity.
        """
        raise NotImplementedError

    def paged_mqa_logits(
        self,
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
        clean_logits=False,
    ):
        """Return FP32 scores for Q[B,next_n,H,D] and paged quantized keys.

        Context lengths and physical block tables are device-resident inputs
        that may change on graph replay. Output is [B*next_n,max_model_len].
        FP8 pages contain packed key vectors followed by FP32 per-key scales.
        These calls read cache storage without mutating it.
        """
        raise NotImplementedError

    def indexer_topk_prefill(
        self, logits, starts, ends, indices, rows, stride0, stride1, k
    ):
        """Write top-k indices in each [start, end) window, padding with -1."""
        raise NotImplementedError

    def indexer_topk_decode(
        self, logits, next_n, seq_lens, indices, rows, stride0, stride1, k
    ):
        """Write top-k indices from per-row ends or per-request final lengths."""
        raise NotImplementedError

    def cp_gather_indexer_k_quant_cache(self, cache, keys, scales, tables, cu_lens):
        """Gather physical FP8 pages and scales into caller-owned output buffers."""
        raise NotImplementedError

    def staged_sparse_mla_fwd(
        self,
        q,
        kv,
        indices,
        scale,
        topk_length,
        out,
        maximum,
        lse,
        scores,
        probs,
        factor,
        partial,
    ):
        """Write BF16 attention and FP32 statistics using caller-managed scratch."""
        raise NotImplementedError

    def mhc_post(self, x, residual, post_layer_mix, comb_res_mix):
        """Mix the residual streams using FP32 coefficients."""
        raise NotImplementedError

    def mhc_pre(
        self,
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        *,
        fp32_projection,
    ):
        """Return post weights, combination matrix and the mixed layer input."""
        raise NotImplementedError

    def mhc_fp32_projection(self, rows, weight):
        """Project flattened residuals with FP32 weights."""
        raise NotImplementedError

    def mhc_pre_from_projection(
        self,
        rows,
        projection,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    ):
        """Apply the pre-mix epilogue to a caller-provided FP32 projection."""
        raise NotImplementedError

    def mhc_rms_norm(self, value, weight, eps, *, cast_before_weight):
        """Apply the optional pre-mix RMS normalization."""
        raise NotImplementedError

    def prepare_w8a8_linear_weight(self, weight: torch.Tensor) -> torch.Tensor:
        """Prepare static INT8 [N,K] checkpoint values as scaled-mm B[K,N].

        Providers may select strides, retaining every value and dtype. Called
        once after loading, outside graph capture; no activation/state cache.
        """
        raise NotImplementedError

    def w8a8_scaled_mm(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        *,
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Multiply INT8 A[M,K] and B[K,N] with an INT32 accumulator.

        Apply FP32 per-row and per-output-channel scales, add optional bias[N],
        and return [M,N] in out_dtype. Input quantization belongs to the caller.
        """
        raise NotImplementedError

    @abstractmethod
    def dynamic_per_token_quant_int8(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dynamically quantize each token to symmetric INT8.

        Args:
            x: Floating-point input shaped ``[tokens, hidden_size]``.

        Returns:
            Tuple of the INT8 output and FP32 per-token scales.
        """
        pass

    # ==================== Activation Operators ====================

    def rms_norm_sigmoid_gate(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
        *,
        rms_weight: torch.Tensor,
        rms_eps: float,
    ) -> torch.Tensor:
        """Weight FP32 RMS-normalized rows, then apply sigmoid(gate) and cast to x.dtype."""
        raise NotImplementedError

    def silu_and_mul_with_clamp(
        self, gate: torch.Tensor, up: torch.Tensor, limit: float
    ) -> torch.Tensor:
        """Clamp split projections and preserve sigmoid and SiLU intermediate rounding."""
        raise NotImplementedError

    @abstractmethod
    def silu_and_mul(self, x: torch.Tensor) -> torch.Tensor:
        """
        SiLU activation followed by element-wise multiplication.

        Args:
            x: Input tensor of shape [..., 2*d]

        Returns:
            Output tensor of shape [..., d]
        """
        pass

    @abstractmethod
    def gelu_and_mul(self, x: torch.Tensor, approximate: str = "none") -> torch.Tensor:
        """
        GELU activation followed by element-wise multiplication.

        Args:
            x: Input tensor of shape [..., 2*d]
            approximate: GELU approximation mode ("none" or "tanh")

        Returns:
            Output tensor of shape [..., d]
        """
        pass

    # ==================== Normalization Operators ====================

    @abstractmethod
    def rms_norm(
        self,
        x: torch.Tensor,
        residual: Optional[torch.Tensor],
        weight: torch.Tensor,
        epsilon: float,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        RMS normalization.

        Args:
            x: Input tensor
            residual: Optional residual tensor
            weight: Normalization weight
            epsilon: Small constant for numerical stability

        Returns:
            Normalized tensor, or tuple of (normalized, residual) if residual is provided
        """
        pass

    # ==================== Position Embedding Operators ====================

    @abstractmethod
    def rotary_embedding(
        self,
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
            query: Query tensor
            key: Key tensor
            cos: Cosine cache
            sin: Sine cache
            position_ids: Position indices
            rotary_interleaved: Whether to use interleaved rotary
            inplace: Whether to modify tensors in-place

        Returns:
            Tuple of (embedded_query, embedded_key)
        """
        pass

    # ==================== Attention Backend ====================

    @abstractmethod
    def attention_backend(self, use_mla: bool = False, use_sparse: bool = False) -> str:
        """
        Get the attention backend class path for this platform.

        This method returns the fully qualified class path of the attention
        backend implementation suitable for the current hardware platform.

        Args:
            use_mla: Whether to use Multi-head Latent Attention (MLA)
            use_sparse: Whether to use sparse attention

        Returns:
            Fully qualified class path string, e.g.:
            - "vllm_fl.dispatch.backends.vendor.ascend.impl.attention.AscendAttentionBackend"
            - "vllm_fl.dispatch.backends.flaggems.impl.attention.AttentionFLBackend"
        """
        pass
