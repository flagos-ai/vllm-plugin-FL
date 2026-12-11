# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""MACA BF16 sparse MLA with vLLM's native index conversion and paged layout."""

import torch
from torch.nn import functional as F

from vllm.config import get_current_vllm_config
from vllm.v1.attention.backends.mla.flashmla_sparse import (
    FlashMLASparseBackend,
    FlashMLASparseImpl,
)


class MacaSparseMLABackend(FlashMLASparseBackend):
    supported_kv_cache_dtypes = ["auto", "bfloat16"]

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [512]

    @classmethod
    def supports_compute_capability(cls, capability) -> bool:
        # MACA exposes its own sparse operator independently of CUDA SM versions.
        try:
            from flash_mla import flash_mla_interface
        except ImportError:
            return False

        return callable(getattr(flash_mla_interface, "flash_mla_sparse_fwd", None))

    @classmethod
    def supports_combination(
        cls,
        head_size,
        dtype,
        kv_cache_dtype,
        block_size,
        use_mla,
        has_sink,
        use_sparse,
        use_mm_prefix,
        device_capability,
    ) -> str | None:
        config = get_current_vllm_config().model_config.hf_text_config
        if getattr(config, "qk_rope_head_dim", None) != 0:
            return "MACA BF16 sparse MLA requires a NoPE cache"
        return None

    @staticmethod
    def get_impl_cls() -> type["MacaSparseMLAImpl"]:
        return MacaSparseMLAImpl


class MacaSparseMLAImpl(FlashMLASparseImpl):
    supports_dcp = False
    supports_pcp = False

    def __init__(self, *args, **kwargs):
        from vllm_fl.dispatch.backends.vendor.metax.impl.attention.ops._kernel_utils import (
            has_cuda_or_composite_kernel,
        )

        super().__init__(*args, **kwargs)
        if not has_cuda_or_composite_kernel("_C_cache_ops::gather_and_maybe_dequant_cache"):
            # vLLM routes prefill to its top-k MQA path when context KV cannot
            # be gathered for dense MHA on this device.
            self.supports_dense_mha_prefill = False
        self._fgv_cache_writer = None
        if not has_cuda_or_composite_kernel("_C_cache_ops::concat_and_cache_mla"):
            from flaggems_vllm.ops import concat_and_cache_mla

            self._fgv_cache_writer = concat_and_cache_mla

    def do_kv_cache_update(
        self, kv_c_normed, k_pe, kv_cache, slot_mapping, kv_cache_dtype, k_scale
    ):
        if self._fgv_cache_writer is None:
            return super().do_kv_cache_update(
                kv_c_normed, k_pe, kv_cache, slot_mapping, kv_cache_dtype, k_scale
            )
        if kv_cache.numel() == 0:
            return
        # Slot mappings cover the live rows, even if the runner pads the inputs.
        slots = slot_mapping.flatten().contiguous()
        if slots.dtype == torch.int32:
            # Page strides are measured in elements and can exceed 32-bit offsets.
            slots = slots.long()
        rows = slots.numel()
        self._fgv_cache_writer(
            kv_c_normed[:rows],
            k_pe[:rows].squeeze(1),
            kv_cache,
            slots,
            "auto" if kv_cache_dtype == "bfloat16" else kv_cache_dtype,
            k_scale,
        )

    def _bf16_flash_mla_kernel(
        self,
        q,
        kv_c_and_k_pe_cache,
        topk_indices,
        topk_length=None,
        actual_num_heads=None,
        out=None,
    ):
        from flash_mla.flash_mla_interface import flash_mla_sparse_fwd

        num_heads = q.shape[1] if actual_num_heads is None else actual_num_heads
        # The NoPE tuple path already uses the upstream head-padded workspace.
        if q.shape[1] < 64:
            q = F.pad(q, (0, 0, 0, 64 - q.shape[1]))
        kv = kv_c_and_k_pe_cache.view(-1, 1, q.shape[-1])
        indices = topk_indices.view(q.shape[0], 1, -1)
        result, _, lse = flash_mla_sparse_fwd(
            q, kv, indices, self.softmax_scale, topk_length=topk_length, out=out
        )
        return result[:, :num_heads], lse[:, :num_heads]
