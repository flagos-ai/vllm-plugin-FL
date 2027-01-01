# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""MACA BF16 sparse MLA with vLLM's native index conversion and paged layout."""

import torch
from torch.nn import functional as F

from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.v1.attention.backends.mla.flashmla_sparse import (
    FlashMLASparseBackend,
    FlashMLASparseImpl,
)
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_fl.dispatch import resolve_op
from vllm_fl.dispatch.config import get_effective_config

logger = init_logger(__name__)


def _tp8_staged_mode():
    mode = get_effective_config().get("sparse_mla", {}).get("tp8_head_padding", "sdk")
    if mode not in ("staged", "sdk"):
        raise ValueError("sparse_mla.tp8_head_padding must be staged or sdk")
    return mode


def _query_partition_threshold(choice, staged_enabled, capacity):
    if choice is None or choice is False:
        return None
    if not isinstance(choice, dict) or set(choice) != {"min_tokens"}:
        raise ValueError("sparse_mla.query_cp requires only min_tokens")
    minimum = choice["min_tokens"]
    if type(minimum) is not int or not 1 <= minimum <= capacity:
        raise ValueError("Invalid sparse_mla.query_cp.min_tokens")
    if not staged_enabled:
        raise ValueError("MLA query CP requires the qualified C550 TP8 staged scope")
    return minimum


def _tp8_staged_scope(config, num_heads, kv_cache_dtype):
    text = config.model_config.hf_text_config
    parallel = config.parallel_config
    return (
        getattr(text, "model_type", None)
        in ("glm5_next", "glm5_next_text", "glm5_next_mtp")
        and getattr(text, "num_attention_heads", None) == 64
        and getattr(text, "kv_lora_rank", None) == 512
        and getattr(text, "qk_rope_head_dim", None) == 0
        and num_heads == 8
        and kv_cache_dtype in ("auto", "bfloat16")
        and parallel.tensor_parallel_size == 8
        and parallel.pipeline_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and not parallel.use_ubatching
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
        if not has_cuda_or_composite_kernel(
            "_C_cache_ops::gather_and_maybe_dequant_cache"
        ):
            # vLLM routes prefill to its top-k MQA path when context KV cannot
            # be gathered for dense MHA on this device.
            self.supports_dense_mha_prefill = False
        self._fgv_cache_writer = None
        if not has_cuda_or_composite_kernel("_C_cache_ops::concat_and_cache_mla"):
            from flaggems_vllm.ops import concat_and_cache_mla

            self._fgv_cache_writer = concat_and_cache_mla
        config = get_current_vllm_config()
        mode = _tp8_staged_mode()
        self._tp8_staged_enabled = (
            mode == "staged"
            and _tp8_staged_scope(config, self.num_heads, self.kv_cache_dtype)
            and "C550" in torch.cuda.get_device_name()
        )
        self._tp8_skip_query_copy = self._tp8_staged_enabled and (
            get_effective_config()
            .get("sparse_mla", {})
            .get("skip_nope_query_copy", False)
        )
        if self._tp8_staged_enabled:
            self._staged = resolve_op("staged_sparse_mla_fwd")
            self._tp8_max_tokens = config.scheduler_config.max_num_batched_tokens
            capacity = self._tp8_max_tokens
            # Shape-only plans use PV splits 8/2/4 up to SQ 8/64/256.
            partial_rows = max(
                min(capacity, 8) * 8,
                min(capacity, 64) * 2,
                min(capacity, 256) * 4,
            )
            self._tp8_workspace_start = len(self.workspace_specs)
            self.workspace_specs.extend(
                [
                    ((capacity, 8, 2176), torch.float32),
                    ((capacity, 8, 2176), torch.bfloat16),
                    ((capacity, 8), torch.float32),
                    ((partial_rows, 8, 512), torch.float32),
                ]
            )
            # Reserve before memory profiling and graph capture. The manager
            # owns capacity, ubatch/lane isolation and stable scratch addresses.
            current_workspace_manager().get_simultaneous(*self.workspace_specs)
        self._tp8_query_partition = None
        self._tp8_query_partition_min = _query_partition_threshold(
            get_effective_config().get("sparse_mla", {}).get("query_cp"),
            self._tp8_staged_enabled,
            config.scheduler_config.max_num_batched_tokens,
        )
        if self._tp8_query_partition_min is not None:
            from vllm.distributed import get_tp_group

            from vllm_fl.worker.mla_query_partition import MLAQueryPartition

            self._tp8_query_partition = MLAQueryPartition(
                current_workspace_manager(), get_tp_group(), self._tp8_max_tokens
            )
            self._tp8_query_partition.warmup_collectives()
            torch.cuda.synchronize()
            logger.info_once(
                "MetaX MLA-only query CP: TP8 weights, real SDK64 heads, min_tokens=%d",
                self._tp8_query_partition_min,
            )
        logger.info_once(
            "MetaX GLM5Next TP8 sparse MLA: %s (text_model_type=%s, local_heads=%d)",
            "staged head-padding path" if self._tp8_staged_enabled else "SDK path",
            config.model_config.hf_text_config.model_type,
            self.num_heads,
        )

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

    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        # Native forward_mqa already accepts a tensor or a (NoPE, RoPE) tuple.
        # With no RoPE, the tensor is exactly the tuple's concatenated value.
        if (
            getattr(self, "_tp8_skip_query_copy", False)
            and isinstance(q, tuple)
            and len(q) == 2
            and q[0].ndim == q[1].ndim == 3
            and q[0].shape[1:] == (8, 512)
            and q[1].shape == (q[0].shape[0], 8, 0)
            and q[0].dtype == torch.bfloat16
            and q[0].device.type == "cuda"
            and q[0].stride(-1) == 1
        ):
            q = q[0]
        return super().forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)

    def _bf16_flash_mla_kernel(
        self,
        q,
        kv_c_and_k_pe_cache,
        topk_indices,
        topk_length=None,
        actual_num_heads=None,
        out=None,
    ):
        num_heads = q.shape[1] if actual_num_heads is None else actual_num_heads
        if (
            getattr(self, "_tp8_staged_enabled", False)
            and num_heads == 8
            and q.dtype == kv_c_and_k_pe_cache.dtype == torch.bfloat16
            and q.device.type == "cuda"
            and q.device == kv_c_and_k_pe_cache.device == topk_indices.device
            and q.stride(-1) == kv_c_and_k_pe_cache.stride(-1) == 1
            and topk_indices.dtype == torch.int32
            and (
                topk_length is None
                or (
                    topk_length.dtype == torch.int32
                    and topk_length.is_contiguous()
                    and topk_length.device == q.device
                )
            )
            and q.shape[1] in (8, 64)
            and q.shape[-1] == kv_c_and_k_pe_cache.shape[-1] == 512
            and q.shape[0] <= self._tp8_max_tokens
            and topk_indices.shape[-1] == 2176
        ):
            partition = getattr(self, "_tp8_query_partition", None)
            if partition is not None and q.shape[0] >= self._tp8_query_partition_min:
                return partition.run(
                    q[:, :8],
                    kv_c_and_k_pe_cache,
                    topk_indices,
                    topk_length,
                    self._sdk_sparse_mla,
                    out,
                )
            logger.info_once(
                "Using TP8 staged sparse MLA (%d heads -> 8 effective heads).",
                q.shape[1],
            )
            return self._tp8_staged_kernel(
                q[:, :8], kv_c_and_k_pe_cache, topk_indices, topk_length, out
            )
        return self._sdk_sparse_mla(
            q,
            kv_c_and_k_pe_cache,
            topk_indices,
            topk_length,
            actual_num_heads,
            out,
        )

    def _sdk_sparse_mla(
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

    def _tp8_staged_kernel(self, q, cache, indices, lengths, out):
        tokens = q.shape[0]
        buffers = current_workspace_manager().get_simultaneous(*self.workspace_specs)
        scores, probs, factor, partial = buffers[self._tp8_workspace_start :]
        if out is None:
            result = torch.empty((tokens, 8, 512), device=q.device, dtype=q.dtype)
        else:
            result = out[:, :8]
            if (
                result.shape != (tokens, 8, 512)
                or result.dtype != q.dtype
                or result.device != q.device
                or result.stride(-1) != 1
                or result.stride(1) < 512
                or (tokens > 1 and result.stride(0) < 7 * result.stride(1) + 512)
            ):
                raise ValueError("Invalid TP8 sparse MLA output buffer")
            if any(
                torch._C._overlaps(result, x)
                for x in (q, cache, indices, lengths)
                if x is not None
            ):
                raise ValueError("Sparse MLA output must not alias inputs")
        maximum = torch.empty((tokens, 8), device=q.device, dtype=torch.float32)
        lse = torch.empty_like(maximum)
        self._staged(
            q,
            cache.view(-1, 1, 512),
            indices.view(tokens, 1, 2176),
            self.softmax_scale,
            lengths,
            result,
            maximum,
            lse,
            scores[:tokens],
            probs[:tokens],
            factor[:tokens],
            partial,
        )
        return result, lse
