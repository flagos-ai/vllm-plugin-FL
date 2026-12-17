# Copyright (c) 2026 BAAI. All rights reserved.

"""vLLM sparse attention metadata with dispatched BF16 MLA operators."""

from contextlib import nullcontext

from vllm.config import get_current_vllm_config
from vllm.v1.attention.backends.mla.flashmla_sparse import (
    FlashMLASparseBackend,
    FlashMLASparseImpl,
    FlashMLASparseMetadata,
)
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend

from vllm_fl.dispatch import with_denied_vendors
from vllm_fl.ops.indexer import get_sparse_manager


class SparseMLAFLBackend(FlashMLASparseBackend):
    draft_metadata_type = FlashMLASparseMetadata
    supported_kv_cache_dtypes = ["auto", "bfloat16"]

    @staticmethod
    def get_name() -> str:
        return "FLAGGEMS_MLA_SPARSE"

    @staticmethod
    def get_impl_cls():
        return SparseMLAFLImpl


class SparseMLAFLIndexerBackend(DeepseekV32IndexerBackend):
    @staticmethod
    def get_supported_kernel_block_sizes():
        # The indexer and sparse attention share the KV manager's page size.
        return SparseMLAFLBackend.get_supported_kernel_block_sizes()


class SparseMLAFLImpl(FlashMLASparseImpl):
    _excluded_vendors = ()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Speculative verification can reorder the same tokens across batches.
        if get_current_vllm_config().speculative_config is not None:
            candidates = get_sparse_manager().resolve_candidates("flash_mla_sparse_fwd")
            self._excluded_vendors = tuple(
                impl.vendor
                for impl in candidates
                if impl.vendor
                and not getattr(impl.fn, "supports_batch_invariance", False)
            )

    def do_kv_cache_update(
        self, kv_c_normed, k_pe, kv_cache, slot_mapping, kv_cache_dtype, k_scale
    ):
        if kv_cache.numel():
            get_sparse_manager().call(
                "concat_and_cache_mla",
                kv_c_normed,
                k_pe.squeeze(1),
                kv_cache,
                slot_mapping.flatten(),
                kv_cache_dtype=kv_cache_dtype,
                scale=k_scale,
            )

    def forward_mqa(self, q, kv_cache, attn_metadata, layer):
        if isinstance(q, tuple):
            nope, rope = q
            q = self.q_concat_buffer[: nope.shape[0]]
            get_sparse_manager().call("concat_mla_q", nope, rope, q)
        local = self.topk_indices_buffer[: q.shape[0]]
        table = attn_metadata.block_table
        block_size = attn_metadata.block_size
        # Graph padding can leave indices beyond this batch's block table.
        local = local.masked_fill(local >= table.shape[1] * block_size, -1)
        indices, lengths = get_sparse_manager().call(
            "compute_global_topk_indices_and_lens",
            local,
            attn_metadata.req_id_per_token,
            table,
            block_size,
        )
        kv = kv_cache.view(-1, 1, kv_cache.shape[-1])
        # Masked lanes in native kernels can still load the reserved null slot.
        kv[0].zero_()
        policy = (
            with_denied_vendors(*self._excluded_vendors)
            if self._excluded_vendors
            else nullcontext()
        )
        with policy:
            output, _, _ = get_sparse_manager().call(
                "flash_mla_sparse_fwd",
                q,
                kv,
                indices.unsqueeze(1),
                self.softmax_scale,
                topk_length=lengths,
            )
        return output, None
