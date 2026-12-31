# SPDX-License-Identifier: Apache-2.0
"""MetaX Sparse MLA backend with shape-dispatched decode and head packing.

tokens <= 32   decode kernel; M25 on 8 local ranks packs heads
tokens >= 512  node-local head packing
otherwise      FlashMLA sparse prefill kernel
"""

from typing import Any, ClassVar

import torch
import torch.distributed as dist

from vllm.config.cache import CacheDType
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import SparseMLAAttentionImpl
from vllm.v1.attention.backends.mla.flashmla_sparse import (
    FlashMLASparseBackend,
    FlashMLASparseImpl,
)

from ..ops.flashmla import flash_mla_sparse_decode, flash_mla_sparse_fwd

MIN_PACKING_TOKENS = 512
MAX_DECODE_ENTRY_TOKENS = 32
_local_group = None
_local_rank = 0
_local_size = 1
_decode_packing_buffers = {}
_decode_packing_metadata_buffers = {}


def _init_local_group() -> None:
    global _local_group, _local_rank, _local_size

    from vllm.distributed import get_tp_group

    tp_group = get_tp_group()
    local_size = torch.cuda.device_count()
    if tp_group.world_size == local_size:
        _local_group = tp_group.device_group
        _local_rank = tp_group.rank_in_group
        _local_size = tp_group.world_size
        return

    rank_groups = [
        tp_group.ranks[start : start + local_size]
        for start in range(0, tp_group.world_size, local_size)
    ]
    for ranks in rank_groups:
        group = dist.new_group(ranks, backend=tp_group.torch_distributed_backend)
        if tp_group.rank in ranks:
            _local_group = group
            _local_rank = ranks.index(tp_group.rank)
            _local_size = len(ranks)


class MacaFlashMLASparseBackend(FlashMLASparseBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["auto", "bfloat16"]

    @staticmethod
    def get_impl_cls() -> type[SparseMLAAttentionImpl[Any]]:
        return MacaFlashMLASparseImpl

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return True


class MacaFlashMLASparseImpl(FlashMLASparseImpl):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._sparse_decode_buffers = {}
        global _local_group
        if _local_group is None:
            _init_local_group()

    def _bf16_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_length: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens, num_heads, head_size = q.shape
        kv_cache = kv_cache.view(-1, 1, kv_cache.shape[-1])

        if num_tokens <= MAX_DECODE_ENTRY_TOKENS:
            if num_tokens == 25 and _local_size == 8 and num_heads * _local_size == 32:
                return self._sparse_decode_head_packing_kernel(
                    q, kv_cache, topk_indices
                )
            return self._sparse_decode_kernel(q, kv_cache, topk_indices)

        if (
            num_tokens >= MIN_PACKING_TOKENS
            and num_heads * _local_size <= self.prefill_padding
        ):
            return self._head_packing_kernel(q, kv_cache, topk_indices, topk_length)

        if num_heads % self.prefill_padding != 0:
            q_padded = q.new_empty((num_tokens, self.prefill_padding, head_size))
            q_padded[:, :num_heads] = q
            q = q_padded

        output = flash_mla_sparse_fwd(
            q,
            kv_cache,
            topk_indices.view(num_tokens, 1, -1),
            self.softmax_scale,
            topk_length=topk_length,
        )[0]
        return output[:, :num_heads]

    def _sparse_decode_kernel(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        buffer_store: dict | None = None,
    ) -> torch.Tensor:
        num_tokens, num_heads, _ = q.shape
        topk = topk_indices.shape[-1]
        key = (num_tokens, num_heads, topk, q.device.index)
        if buffer_store is None:
            buffer_store = self._sparse_decode_buffers
        buffers = buffer_store.get(key)
        if buffers is None:
            import flash_mla

            cache_seqlens = torch.full(
                (num_tokens,), topk, dtype=torch.int32, device=q.device
            )
            block_table = torch.zeros(
                (num_tokens, 1), dtype=torch.int32, device=q.device
            )
            tile_scheduler_metadata, num_splits = (
                flash_mla.flash_mla_interface.get_mla_metadata(
                    cache_seqlens,
                    num_heads,
                    1,
                    num_heads_q=num_heads,
                    is_fp8_kvcache=False,
                    topk=topk,
                )
            )
            # The checked path handles both full and partially-filled top-k
            # buffers, so one static buffer is valid for CUDA Graph replay.
            all_valid = torch.zeros(
                (num_tokens, 1, 1), dtype=torch.bool, device=q.device
            )
            buffers = (
                cache_seqlens,
                block_table,
                tile_scheduler_metadata,
                num_splits,
                all_valid,
            )
            buffer_store[key] = buffers

        return flash_mla_sparse_decode(
            q,
            kv_cache,
            topk_indices,
            self.softmax_scale,
            *buffers,
        )

    def _sparse_decode_head_packing_kernel(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens, num_heads, head_size = q.shape
        chunk_tokens = (num_tokens + _local_size - 1) // _local_size
        padded_tokens = chunk_tokens * _local_size
        packed_heads = num_heads * _local_size
        key = (
            q.device.index,
            q.dtype,
            num_tokens,
            num_heads,
            head_size,
            topk_indices.shape[-1],
            self.kv_lora_rank,
        )
        buffers = _decode_packing_buffers.get(key)
        if buffers is None:
            exchange_input = q.new_zeros((padded_tokens, num_heads, head_size))
            exchanged_q = torch.empty_like(exchange_input)
            packed_q = q.new_empty((chunk_tokens, _local_size, num_heads, head_size))
            local_indices = topk_indices.new_full(
                (chunk_tokens, *topk_indices.shape[1:]), -1
            )
            send_output = q.new_empty(
                (_local_size, chunk_tokens, num_heads, self.kv_lora_rank)
            )
            exchanged_output = torch.empty_like(send_output)
            buffers = (
                exchange_input,
                exchanged_q,
                packed_q,
                local_indices,
                send_output,
                exchanged_output,
            )
            _decode_packing_buffers[key] = buffers

        (
            exchange_input,
            exchanged_q,
            packed_q,
            local_indices,
            send_output,
            exchanged_output,
        ) = buffers
        exchange_input[:num_tokens].copy_(q)
        dist.all_to_all_single(exchanged_q, exchange_input, group=_local_group)
        packed_q.copy_(
            exchanged_q.view(_local_size, chunk_tokens, num_heads, head_size).permute(
                1, 0, 2, 3
            )
        )

        token_start = _local_rank * chunk_tokens
        token_end = min(token_start + chunk_tokens, num_tokens)
        local_tokens = max(0, token_end - token_start)
        if local_tokens == chunk_tokens:
            decode_indices = topk_indices[token_start:token_end]
        else:
            decode_indices = local_indices
        if local_tokens and local_tokens != chunk_tokens:
            local_indices[:local_tokens].copy_(topk_indices[token_start:token_end])

        output = self._sparse_decode_kernel(
            packed_q.view(chunk_tokens, packed_heads, head_size),
            kv_cache,
            decode_indices,
            buffer_store=_decode_packing_metadata_buffers,
        )
        send_output.copy_(
            output.view(
                chunk_tokens,
                _local_size,
                num_heads,
                self.kv_lora_rank,
            ).permute(1, 0, 2, 3)
        )
        dist.all_to_all_single(exchanged_output, send_output, group=_local_group)
        return exchanged_output.reshape(padded_tokens, num_heads, self.kv_lora_rank)[
            :num_tokens
        ]

    def _head_packing_kernel(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_length: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens, num_heads, head_size = q.shape
        chunk_tokens = (num_tokens + _local_size - 1) // _local_size
        padded_tokens = chunk_tokens * _local_size

        exchange_input = q.new_zeros((padded_tokens, num_heads, head_size))
        exchange_input[:num_tokens] = q
        exchanged_q = torch.empty_like(exchange_input)
        dist.all_to_all_single(exchanged_q, exchange_input, group=_local_group)
        packed_q = (
            exchanged_q.view(_local_size, chunk_tokens, num_heads, head_size)
            .permute(1, 0, 2, 3)
            .reshape(chunk_tokens, _local_size * num_heads, head_size)
        )

        token_start = _local_rank * chunk_tokens
        token_end = min(token_start + chunk_tokens, num_tokens)
        local_tokens = token_end - token_start
        local_indices = topk_indices.new_full(
            (chunk_tokens, *topk_indices.shape[1:]), -1
        )
        local_indices[:local_tokens] = topk_indices[token_start:token_end]
        local_lengths = topk_length.new_zeros((chunk_tokens,))
        local_lengths[:local_tokens] = topk_length[token_start:token_end]

        padded_q = packed_q.new_empty((chunk_tokens, self.prefill_padding, head_size))
        packed_heads = packed_q.shape[1]
        padded_q[:, :packed_heads] = packed_q
        output = flash_mla_sparse_fwd(
            padded_q,
            kv_cache,
            local_indices.view(chunk_tokens, 1, -1),
            self.softmax_scale,
            topk_length=local_lengths,
        )[0][:, :packed_heads]

        send_output = (
            output.view(
                chunk_tokens,
                _local_size,
                num_heads,
                self.kv_lora_rank,
            )
            .permute(1, 0, 2, 3)
            .contiguous()
        )
        exchanged_output = torch.empty_like(send_output)
        dist.all_to_all_single(exchanged_output, send_output, group=_local_group)
        return exchanged_output.reshape(padded_tokens, num_heads, self.kv_lora_rank)[
            :num_tokens
        ]
