# Copyright (c) 2026 BAAI. All rights reserved.

"""Portable MLA (Multi-head Latent Attention) backend for Hygon (DCU).

Correctness first: this backend makes DeepSeek-V2/V3 style models *runnable* on
DCU without a vendor MLA kernel.

* Decode (weight-absorbed MQA) is expressed with plain PyTorch: gather the
  paged latent cache per request, then matmul + softmax + matmul.
* Prefill (non-absorbed MHA) is delegated to
  :class:`~.mla_prefill.HygonSDPAMLAPrefillBackend`, a dense PyTorch SDPA
  implementation mirroring the upstream CPU MLA prefill backend.

It is not a tuned kernel and is expected to be much slower than a native MLA
implementation. Replace :meth:`HygonMLAImpl.forward_mqa` with a DCU kernel (and
swap the prefill backend) when one becomes available; the routing in
``hygon.py`` does not need to change.
"""

from typing import ClassVar

import torch

from vllm.config.cache import CacheDType
from vllm.model_executor.layers.attention.mla_attention import (
    MLACommonBackend,
    MLACommonImpl,
    MLACommonMetadata,
)
from vllm.v1.attention.backend import (
    AttentionLayer,
    AttentionType,
    MultipleOf,
)


class HygonMLABackend(MLACommonBackend):
    """Attention backend descriptor for Hygon MLA."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
    ]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["auto"]

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        # DeepSeek-V2/V3 latent cache size = kv_lora_rank(512) + rope(64).
        return [576]

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec=None,
    ) -> list[int | MultipleOf]:
        return [16]

    @classmethod
    def supports_block_size(cls, block_size: int | None) -> bool:
        return block_size is None or block_size == 16

    @staticmethod
    def get_name() -> str:
        return "HYGON_MLA"

    @staticmethod
    def get_impl_cls() -> type["HygonMLAImpl"]:
        return HygonMLAImpl


class HygonMLAImpl(MLACommonImpl[MLACommonMetadata]):
    """MLA implementation for Hygon using dense PyTorch math."""

    # Decode only produces the output tensor; LSE is never requested because
    # DCP is not enabled on this path.
    can_return_lse_for_decode: bool = False

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        # MLA-specific arguments (forwarded from `MLAAttention`).
        **mla_args,
    ) -> None:
        # Skip `MLACommonImpl.__init__`: the parent picks a GPU prefill kernel
        # and raises when none is available. Prefill is selected separately by
        # the platform hook (`PlatformFL.get_mla_prefill_backend_cls`).
        if kv_sharing_target_layer_name is not None:
            raise NotImplementedError("KV sharing is not supported for MLA")
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError("Hygon MLA only supports decoder self-attention.")
        if alibi_slopes or sliding_window or logits_soft_cap:
            raise NotImplementedError(
                "Hygon MLA does not support alibi_slopes / sliding_window / "
                "logits_soft_cap."
            )

        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype

        self.q_lora_rank = mla_args["q_lora_rank"]
        self.kv_lora_rank = mla_args["kv_lora_rank"]
        self.qk_nope_head_dim = mla_args["qk_nope_head_dim"]
        self.qk_rope_head_dim = mla_args["qk_rope_head_dim"]
        self.qk_head_dim = mla_args["qk_head_dim"]
        self.v_head_dim = mla_args["v_head_dim"]
        self.kv_b_proj = mla_args["kv_b_proj"]
        self.indexer = mla_args.get("indexer")
        self.q_pad_num_heads = mla_args.get("q_pad_num_heads")
        self.supports_quant_query_input = False

        # Never take the flashinfer specialization of `_concat_k_nope_k_pe`.
        self._use_flashinfer_concat_mla_k = False
        # Prefill already consumes k / v with matching head dims.
        self._pad_v = False

        # Distributed / context-parallel bookkeeping expected by the parent.
        self.dcp_world_size = 1
        self.cp_kv_cache_interleave_size = 1

    # ------------------------------------------------------------------
    # Decode (weight-absorbed MQA)
    # ------------------------------------------------------------------
    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: MLACommonMetadata,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert attn_metadata.decode is not None
        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)
        q = q.contiguous()

        bs, num_heads, head_dim = q.shape
        kv_lora_rank = self.kv_lora_rank
        block_size = kv_c_and_k_pe_cache.shape[1]

        block_table = attn_metadata.decode.block_table
        seq_lens = attn_metadata.decode.seq_lens.to(torch.long)

        out = torch.zeros(bs, num_heads, kv_lora_rank, dtype=q.dtype, device=q.device)
        # Dense per-request math: correct on any accelerator, no paged kernel
        # required. Requests are few during decode, so the Python loop cost is
        # acceptable for a correctness-first path.
        #
        # `torch.index_select` is *not* used here: FlagGems overrides it at the
        # aten dispatcher level with an implementation that permutes the whole
        # input before gathering, which materializes a copy of the entire KV
        # cache on every decode step and OOMs. `embedding` is a plain per-row
        # gather (output has only the requested rows), so it stays cheap.
        flat_cache = kv_c_and_k_pe_cache.view(-1, head_dim)
        block_offsets = torch.arange(block_size, device=q.device)
        for i in range(bs):
            seq_len = int(seq_lens[i])
            if seq_len <= 0:
                continue
            num_blocks = (seq_len + block_size - 1) // block_size
            blocks = block_table[i, :num_blocks].to(torch.long)
            rows = (blocks.unsqueeze(1) * block_size + block_offsets).reshape(-1)
            kv = torch.nn.functional.embedding(rows, flat_cache)[:seq_len]

            q_f = q[i].float()
            kv_f = kv.float()
            scores = torch.matmul(q_f, kv_f.transpose(0, 1)) * self.scale
            probs = torch.softmax(scores, dim=-1)
            out[i] = torch.matmul(probs, kv_f[:, :kv_lora_rank]).to(q.dtype)

        return out, None

    # ------------------------------------------------------------------
    # KV cache write
    # ------------------------------------------------------------------
    def do_kv_cache_update(
        self,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        kv_cache_dtype: str,
        k_scale: torch.Tensor,
    ) -> None:
        if kv_cache.numel() == 0:
            return
        k_pe_sq = k_pe.squeeze(1)
        kv_lora_rank = kv_c_normed.shape[-1]
        pe_dim = k_pe_sq.shape[-1]
        flat = kv_cache.view(-1, kv_lora_rank + pe_dim)
        slots = slot_mapping.flatten().to(torch.long)
        # Padding slots are set to -1 by the scheduler and must be skipped.
        valid_mask = slots >= 0
        if not bool(valid_mask.all()):
            slots = slots[valid_mask]
            kv_c_normed = kv_c_normed[valid_mask]
            k_pe_sq = k_pe_sq[valid_mask]
        target_dtype = flat.dtype
        flat[slots, :kv_lora_rank] = kv_c_normed.to(target_dtype)
        flat[slots, kv_lora_rank:] = k_pe_sq.view(-1, pe_dim).to(target_dtype)
