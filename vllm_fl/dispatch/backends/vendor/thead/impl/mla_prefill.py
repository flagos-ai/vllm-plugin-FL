# Copyright (c) 2026 BAAI. All rights reserved.

"""MLA prefill backend for the T-Head PPU.

vLLM 0.32 splits MLA attention into a decode backend (upstream
``TritonMLABackend``, routed from the dispatch table) and a separate prefill
backend. The platform selector only offers ``FLASH_ATTN`` prefill, whose
``is_available()`` is gated on ``vllm.vllm_flash_attn`` -- a CUDA extension
that a ``VLLM_TARGET_DEVICE=empty`` build never compiles. On PPU the selector
therefore finds no valid prefill backend and MLA models cannot start.

This module registers a prefill backend that runs the same varlen causal
attention through the PPU ``flash_attn_3`` wheel already used by the dense
``TheadFlashAttentionBackend``, so MLA models reuse the validated FA3 bridge
instead of a second kernel path.
"""

from __future__ import annotations

import torch

from vllm.v1.attention.backends.mla.prefill.base import (
    MLADimensions,
    MLAPrefillBackend,
)


class TheadMLAPrefillBackend(MLAPrefillBackend):
    """MLA prefill over the PPU FA3 wheel."""

    supported_mla_dimensions = [
        # DeepSeek-V3 / V3.1 and GLM-style layouts.
        MLADimensions(qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128),
        MLADimensions(qk_nope_head_dim=192, qk_rope_head_dim=64, v_head_dim=256),
        MLADimensions(qk_nope_head_dim=64, qk_rope_head_dim=64, v_head_dim=128),
    ]

    @staticmethod
    def get_name() -> str:
        return "THEAD_FA3"

    @classmethod
    def is_available(cls) -> bool:
        try:
            import flash_attn_3._C  # noqa: F401

            return True
        except (ImportError, OSError):
            return False

    def __init__(
        self,
        num_heads: int,
        scale: float,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        vllm_config,
    ) -> None:
        super().__init__(
            num_heads=num_heads,
            scale=scale,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            vllm_config=vllm_config,
        )
        from .attention import _thead_flash_attn_varlen_func

        self._varlen = _thead_flash_attn_varlen_func
        self._qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        # The PPU wheel takes one head size for Q/K/V; MLA's value head is
        # narrower, so pad V up and slice the result back afterwards.
        self._requires_v_padding = v_head_dim != self._qk_head_dim

    def _run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        *,
        causal: bool,
        return_softmax_lse: bool,
    ):
        attention_v = v
        if self._requires_v_padding:
            attention_v = torch.nn.functional.pad(
                v, [0, self._qk_head_dim - v.shape[-1]], value=0.0
            )

        result = self._varlen(
            q,
            k,
            attention_v,
            max_seqlen_q=max_seqlen_q,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_k=max_seqlen_k,
            cu_seqlens_k=cu_seqlens_k,
            softmax_scale=self.scale,
            causal=causal,
            return_softmax_lse=return_softmax_lse,
        )
        if return_softmax_lse:
            out, softmax_lse = result
            return self._slice_v_dim(out), softmax_lse
        return self._slice_v_dim(result)

    def _slice_v_dim(self, tensor: torch.Tensor) -> torch.Tensor:
        """Slice the padded V head dim and keep a contiguous layout.

        The PPU FA3 wheel returns ``[tokens, heads, qk_head_dim]``. Slicing the
        last dimension to ``v_head_dim`` preserves the wider head stride, which
        breaks upstream's ``merge_attn_states`` assertion that prefix/suffix
        outputs share the accumulating buffer's head stride. Materialise the
        sliced view so every MLA partial has ``stride(1) == v_head_dim``.
        """
        if tensor.shape[-1] != self.v_head_dim:
            tensor = tensor[..., : self.v_head_dim]
        return tensor.contiguous()

    def run_prefill_new_tokens(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        return_softmax_lse: bool,
        out: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
    ):
        # Fused quantized output is not advertised by this backend, so the
        # caller never supplies `out` / `output_scale` here.
        del out, output_scale
        return self._run(
            q,
            k,
            v,
            self._prefill_metadata.query_start_loc,
            self._prefill_metadata.query_start_loc,
            self._prefill_metadata.max_query_len,
            self._prefill_metadata.max_query_len,
            causal=True,
            return_softmax_lse=return_softmax_lse,
        )

    def run_prefill_context_chunk(
        self,
        chunk,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor | None = None,
    ):
        del out
        return self._run(
            q,
            k,
            v,
            chunk.query_start_loc,
            chunk.cu_seq_lens,
            chunk.max_query_len,
            chunk.max_seq_len,
            causal=False,
            return_softmax_lse=True,
        )
