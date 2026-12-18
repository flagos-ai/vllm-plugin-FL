# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Route MUSA encoder-decoder cross-attention to FlagGems-vllm.

The generic vLLM FlashAttention implementation uses a query tile sized for
long prefill sequences. Whisper cross-attention decodes one token per request
against a fixed 1500-token encoder cache, where that tile wastes most of the
in-flight work. FlagGems-vllm provides a specialized paged cross-attention
kernel for this case.

The patch is scoped to MUSA, ``AttentionType.ENCODER_DECODER``, FP16/BF16,
non-quantized KV caches, short query batches and the standard packed K/V cache
layout. Every unsupported combination falls back to the original vLLM path
before any kernel launch. Once the FlagGems-vllm kernel is invoked, errors are
propagated instead of retrying with the original implementation.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_PATCH_MARK = "_vllm_fl_paged_cross_attention_patch"
_MAX_FAST_QUERY_LEN = 4


def _tensor_is_musa(tensor: Any) -> bool:
    return bool(getattr(tensor, "is_musa", False))


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _has_active_sliding_window(window: Any) -> bool:
    if window is None:
        return False
    if isinstance(window, (tuple, list)) and len(window) == 2:
        try:
            return int(window[0]) >= 0 or int(window[1]) >= 0
        except (TypeError, ValueError):
            return True
    if isinstance(window, int):
        return window >= 0
    return True


def _resolve_paged_cross_attention() -> Callable[..., torch.Tensor] | None:
    try:
        from vllm_fl.dispatch import resolve_op

        return resolve_op("paged_cross_attention")
    except (AttributeError, ImportError, LookupError, RuntimeError):
        return None


def _can_use_paged_cross_attention(
    impl: Any,
    attn_metadata: Any,
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    output: torch.Tensor,
    output_scale: torch.Tensor | None,
    output_block_scale: torch.Tensor | None,
) -> bool:
    attn_type = getattr(impl, "attn_type", None)
    if getattr(attn_type, "value", attn_type) != "encoder_decoder":
        return False
    if attn_metadata is None or getattr(attn_metadata, "use_cascade", False):
        return False
    if getattr(attn_metadata, "causal", True) is not False:
        return False
    if (
        getattr(attn_metadata, "scheduler_metadata", None) is not None
        or getattr(attn_metadata, "max_num_splits", 0) not in (None, 0)
        or getattr(attn_metadata, "mm_prefix_query_range_tensor", None) is not None
        or getattr(attn_metadata, "rswa_prefix_lens", None) is not None
        or getattr(attn_metadata, "rswa_window_tensor", None) is not None
    ):
        return False
    if output_scale is not None or output_block_scale is not None:
        return False

    num_actual_tokens = int(getattr(attn_metadata, "num_actual_tokens", 0) or 0)
    max_query_len = int(getattr(attn_metadata, "max_query_len", 0) or 0)
    max_seq_len = int(getattr(attn_metadata, "max_seq_len", 0) or 0)
    if (
        num_actual_tokens <= 0
        or not 1 <= max_query_len <= _MAX_FAST_QUERY_LEN
        or max_seq_len <= 0
    ):
        return False

    if not all(_tensor_is_musa(tensor) for tensor in (query, kv_cache, output)):
        return False
    if not (query.device == kv_cache.device == output.device):
        return False
    if query.dtype not in (torch.float16, torch.bfloat16):
        return False
    if kv_cache.dtype != query.dtype or output.dtype != query.dtype:
        return False
    if query.dim() != 3 or kv_cache.dim() != 4 or output.dim() != 3:
        return False
    if query.shape[0] < num_actual_tokens or output.shape[0] < num_actual_tokens:
        return False
    if output.shape[1:] != query.shape[1:]:
        return False
    if query.stride(2) != 1 or output.stride(2) != 1:
        return False

    head_size = int(getattr(impl, "head_size", 0) or 0)
    num_heads = int(getattr(impl, "num_heads", 0) or 0)
    num_kv_heads = int(getattr(impl, "num_kv_heads", 0) or 0)
    if (
        head_size <= 0
        or not _is_power_of_two(head_size)
        or head_size > 256
        or num_heads <= 0
        or num_kv_heads <= 0
        or num_heads % num_kv_heads != 0
    ):
        return False
    if query.shape[1] != num_heads or query.shape[2] != head_size:
        return False
    if kv_cache.shape[1] != num_kv_heads or kv_cache.shape[3] != 2 * head_size:
        return False
    page_size = int(kv_cache.shape[2])
    if not _is_power_of_two(page_size) or kv_cache.stride(3) != 1:
        return False

    if (
        getattr(impl, "sinks", None) is not None
        or _has_active_sliding_window(getattr(impl, "sliding_window", None))
        or float(getattr(impl, "logits_soft_cap", 0.0) or 0.0) != 0.0
        or getattr(impl, "alibi_slopes", None) is not None
        or getattr(impl, "dcp_world_size", 1) != 1
    ):
        return False
    kv_cache_dtype = getattr(impl, "kv_cache_dtype", "auto")
    if kv_cache_dtype not in (
        "auto",
        "float16",
        "bfloat16",
    ):
        return False
    if kv_cache_dtype != "auto":
        expected_dtype = (
            torch.float16 if kv_cache_dtype == "float16" else torch.bfloat16
        )
        if query.dtype != expected_dtype:
            return False

    seq_lens = getattr(attn_metadata, "seq_lens", None)
    block_table = getattr(attn_metadata, "block_table", None)
    if not isinstance(seq_lens, torch.Tensor) or not isinstance(
        block_table, torch.Tensor
    ):
        return False
    if (
        not _tensor_is_musa(seq_lens)
        or not _tensor_is_musa(block_table)
        or seq_lens.dtype != torch.int32
        or block_table.dtype != torch.int32
        or seq_lens.dim() != 1
        or block_table.dim() != 2
        or seq_lens.stride(0) != 1
        or block_table.stride(1) != 1
        or block_table.shape[0] != seq_lens.shape[0]
        or seq_lens.device != query.device
        or block_table.device != query.device
    ):
        return False

    num_reqs = seq_lens.shape[0]
    if max_query_len == 1:
        if num_actual_tokens != num_reqs:
            return False
    else:
        query_start_loc = getattr(attn_metadata, "query_start_loc", None)
        if (
            not isinstance(query_start_loc, torch.Tensor)
            or not _tensor_is_musa(query_start_loc)
            or query_start_loc.device != query.device
            or query_start_loc.dtype != torch.int32
            or query_start_loc.dim() != 1
            or query_start_loc.stride(0) != 1
            or query_start_loc.shape[0] != num_reqs + 1
        ):
            return False

    num_pages = (max_seq_len + page_size - 1) // page_size
    return num_pages <= block_table.shape[1]


def _build_q_req_idx(
    attn_metadata: Any,
    num_actual_tokens: int,
    num_reqs: int,
    device: torch.device,
) -> torch.Tensor:
    query_start_loc = attn_metadata.query_start_loc
    token_indices = torch.arange(num_actual_tokens, dtype=torch.int32, device=device)
    q_req_idx = (torch.searchsorted(query_start_loc, token_indices, right=True) - 1).to(
        torch.int32
    )
    q_req_idx.clamp_min_(0)
    q_req_idx.clamp_max_(max(num_reqs - 1, 0))
    return q_req_idx


def _make_forward(
    original: Callable[..., torch.Tensor],
    paged_cross_attention: Callable[..., torch.Tensor],
) -> Callable[..., torch.Tensor]:
    def forward(
        self: Any,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Any,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
        *extra_args: Any,
        **extra_kwargs: Any,
    ) -> torch.Tensor:
        if (
            not extra_args
            and not extra_kwargs
            and _can_use_paged_cross_attention(
                self,
                attn_metadata,
                query,
                kv_cache,
                output,
                output_scale,
                output_block_scale,
            )
        ):
            num_actual_tokens = int(attn_metadata.num_actual_tokens)
            max_query_len = int(attn_metadata.max_query_len)
            max_seq_len = int(attn_metadata.max_seq_len)
            num_reqs = int(attn_metadata.seq_lens.shape[0])
            decode_only = max_query_len == 1
            q_req_idx = (
                None
                if decode_only
                else _build_q_req_idx(
                    attn_metadata,
                    num_actual_tokens,
                    num_reqs,
                    query.device,
                )
            )
            # CrossAttentionImpl.forward updates the paged KV cache via
            # do_kv_cache_update before calling FlashAttentionImpl.forward;
            # this fast path only consumes the already-populated cache.
            paged_cross_attention(
                q=query[:num_actual_tokens],
                kv_cache=kv_cache,
                block_table=attn_metadata.block_table,
                seq_lens=attn_metadata.seq_lens,
                q_req_idx=q_req_idx,
                max_seq_len=max_seq_len,
                softmax_scale=self.scale,
                out=output[:num_actual_tokens],
                decode_only=decode_only,
            )
            return output
        return original(
            self,
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale,
            output_block_scale,
            *extra_args,
            **extra_kwargs,
        )

    setattr(forward, _PATCH_MARK, True)
    forward.__wrapped__ = original
    return forward


def apply_musa_paged_cross_attention_patch() -> bool:
    """Install the scoped MUSA cross-attention dispatch when supported."""
    try:
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
    except ImportError as exc:
        logger.warning("Cannot install MUSA paged cross-attention patch: %s", exc)
        return False
    if getattr(FlashAttentionImpl.forward, _PATCH_MARK, False):
        return True
    op = _resolve_paged_cross_attention()
    if op is None:
        logger.info(
            "FlagGems-vllm paged_cross_attention is unavailable; keeping the "
            "original MUSA cross-attention path."
        )
        return False
    original = FlashAttentionImpl.forward
    FlashAttentionImpl.forward = _make_forward(original, op)
    logger.info("MUSA paged cross-attention dispatch installed")
    return True


__all__ = ["apply_musa_paged_cross_attention_patch"]
