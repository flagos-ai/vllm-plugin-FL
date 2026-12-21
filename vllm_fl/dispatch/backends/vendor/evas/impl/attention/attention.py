# Copyright (c) 2026 BAAI. All rights reserved.
"""LPU (evas) GQA attention backend for the FL vLLM plugin.

One FlagGems-vLLM EVAS Triton ``flash_attn_varlen_func`` call per batch --
paged for decode/prefill/mixed (``seqused_k`` = ``seq_lens``, causal offset
Sk - Sq), non-paged for encoder.  KV is written by the Triton
``reshape_and_cache_flash`` in the same forward when available, with PyTorch
indexing kept as the non-LPU/quantized fallback; sliding window and
``logits_soft_cap`` are forwarded; everything else (``alibi_slopes``,
``sinks``, FP8 KV, other attention types) raises ``NotImplementedError``.
"""

from dataclasses import dataclass
from typing import ClassVar

import torch

from vllm.config import VllmConfig
from vllm.utils.torch_utils import is_quantized_kv_cache
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout


def _dense_lpu(tensor: torch.Tensor) -> torch.Tensor:
    """Return a dense zero-offset tensor safe for EVAS Triton buffer_bridge."""
    if not tensor.is_contiguous() or tensor.storage_offset() != 0:
        return tensor.clone(memory_format=torch.contiguous_format)
    if (
        tensor.device.type == "lpu"
        and tensor.numel() > 0
        and getattr(tensor, "split_dim", lambda: -1)() != -1
        and tensor.untyped_storage().size() // tensor.element_size() != tensor.numel()
    ):
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor


def _dense_tokens(tensor: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """Slice to the actual tokens and hand the launcher a dense base."""
    return _dense_lpu(tensor[:num_tokens])


def _split_kv_cache(
    kv_cache: torch.Tensor, head_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose [num_blocks, block_size, num_kv_heads, head_size] K/V views.

    Supports both vLLM 0.32's 4D logical layout ``[B, H, N, 2 * D]`` (preserving
    underlying physical strides) and legacy 5D ``[2, B, N, H, D]`` caches.
    """
    if kv_cache.ndim == 4:
        if kv_cache.shape[-1] != 2 * head_size:
            raise ValueError(
                f"LPU_ATTN requires equal K/V head sizes (got {tuple(kv_cache.shape)}, "
                f"expected last dim {2 * head_size})"
            )
        return kv_cache.transpose(1, 2).split(head_size, dim=-1)
    if kv_cache.ndim == 5 and kv_cache.shape[0] == 2:
        return kv_cache.unbind(0)
    raise ValueError(f"Unsupported LPU_ATTN KV cache shape: {tuple(kv_cache.shape)}")


def _write_flash_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> None:
    """Scatter new K/V rows into the paged cache.

    Prefers the capture-safe EVAS stride-aware Triton ``reshape_and_cache_flash``
    kernel on LPU (zero host syncs, handles both combined 4-D and split 5-D
    views directly).  Falls back to PyTorch indexing for non-LPU tensors or
    quantized KV caches.
    """
    if (
        key.device.type == "lpu"
        and not kv_cache_dtype.startswith("fp8")
        and key.dtype == value.dtype == key_cache.dtype == value_cache.dtype
        and key_cache.stride(3) == 1
        and value_cache.stride(3) == 1
    ):
        from ...local.gems_ops import get_gems_op

        reshape_and_cache_flash = get_gems_op("reshape_and_cache_flash", required=False)
        if reshape_and_cache_flash is not None:
            slots = slot_mapping.flatten()
            if slots.numel() > key.shape[0]:
                slots = slots[: key.shape[0]]
            reshape_and_cache_flash(
                _dense_lpu(key),
                _dense_lpu(value),
                key_cache,
                value_cache,
                _dense_lpu(slots),
                kv_cache_dtype,
                k_scale,
                v_scale,
            )
            return

    if kv_cache_dtype.startswith("fp8"):
        key = (key.float() / k_scale).to(key_cache.dtype)
        value = (value.float() / v_scale).to(value_cache.dtype)
    elif key.dtype != key_cache.dtype:
        key = key.to(key_cache.dtype)
        value = value.to(value_cache.dtype)

    slots = slot_mapping.flatten()[: key.shape[0]]
    if slots.dtype != torch.int32:
        slots = slots.to(torch.int32)

    block_size = key_cache.shape[1]
    blocks = torch.div(slots, block_size, rounding_mode="floor")
    offsets = slots - blocks * block_size

    valid = slots >= 0
    if bool(valid.all()):
        key_cache[blocks, offsets] = key
        value_cache[blocks, offsets] = value
    else:
        key_cache[blocks[valid], offsets[valid]] = key[valid]
        value_cache[blocks[valid], offsets[valid]] = value[valid]


class EvasAttentionBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16
    ]
    # KV cache update happens inside forward() (reshape_and_cache_flash), so
    # vLLM must NOT route do_kv_cache_update additionally — the inverse of the
    # flaggems AttentionFLBackend wiring bug (writes KV only in
    # do_kv_cache_update but never flips this flag).
    forward_includes_kv_cache_update: bool = True

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [32, 64, 96, 128, 160, 192, 224, 256]

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: AttentionSpec | None = None,
    ) -> list[int | MultipleOf]:
        # EVAS paged attention requires a 16-aligned block size; express it
        # in the capability hook so block-size selection sees the constraint
        # before get_kv_cache_shape raises.
        return [MultipleOf(16)]

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type in (
            AttentionType.DECODER,
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
        )

    @classmethod
    def supports_sliding_window(cls) -> bool:
        # The EVAS flash kernel implements the left/right window mask and
        # EvasAttentionBackendImpl forwards sliding_window into both paths.
        return True

    @staticmethod
    def get_impl_cls() -> type["EvasAttentionBackendImpl"]:
        return EvasAttentionBackendImpl

    @staticmethod
    def get_builder_cls() -> type["EvasAttentionMetadataBuilder"]:
        return EvasAttentionMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        if block_size % 16 != 0:
            raise ValueError("Block size must be a multiple of 16.")
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        # vLLM 0.32 replaced the NHD/HND string with KVCacheLayout. LPU keeps
        # the historical default (NHD) unless VLLM_KV_CACHE_LAYOUT says HND.
        import os

        hnd = (os.environ.get("VLLM_KV_CACHE_LAYOUT") or "NHD").upper() == "HND"
        if include_num_layers_dimension:
            layout = KVCacheLayout.BLNHC if hnd else KVCacheLayout.BLHNC
        else:
            layout = KVCacheLayout.LBNHC if hnd else KVCacheLayout.LBHNC
        return layout.stride_order

    @staticmethod
    def get_fp8_dtype_for_flashattn(kv_cache_dtype: str) -> torch.dtype:
        if kv_cache_dtype in ("fp8", "fp8_e4m3"):
            return torch.float8_e4m3fn
        else:
            raise ValueError(f"Unrecognized FP8 dtype: {kv_cache_dtype}")

    @staticmethod
    def use_cascade_attention(*args, **kwargs) -> bool:
        return False


@dataclass
class EvasAttentionMetadata:
    num_actual_tokens: int  # Number of tokens excluding padding.
    max_query_len: int
    query_start_loc: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    causal: bool = True


class EvasAttentionMetadataBuilder(AttentionMetadataBuilder[EvasAttentionMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = (
        AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> EvasAttentionMetadata:
        # Forward the device vectors only: the forward path never reads host
        # copies of query_start_loc / seq_lens / block_table.  A host copy must
        # be added back only together with a reader, in the same change.
        return EvasAttentionMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            max_query_len=common_attn_metadata.max_query_len,
            query_start_loc=common_attn_metadata.query_start_loc,
            max_seq_len=common_attn_metadata.max_seq_len,
            seq_lens=common_attn_metadata.seq_lens,
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping,
            causal=common_attn_metadata.causal,
        )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> EvasAttentionMetadata:
        # Capture with max_model_len so replayed graphs never clamp live decode
        # context lengths to the dummy capture length.
        meta = self.build(0, common_attn_metadata)
        meta.max_seq_len = self.vllm_config.model_config.max_model_len
        return meta


class EvasAttentionBackendImpl(AttentionImpl):

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.num_queries_per_kv = num_heads // num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        if attn_type not in (
            AttentionType.DECODER,
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
        ):
            raise NotImplementedError(
                f"Attention type {attn_type} is not supported by LPU_ATTN"
            )
        self.attn_type = attn_type
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        # Flash-attn (left, right) window, same convention as vLLM's
        # FlashAttentionImpl: decoder SWA is causal so right is 0, while
        # encoder-only is bidirectional.  (-1, -1) means "no window" and is a
        # no-op in the EVAS flash varlen kernel (it skips the window mask).
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        elif attn_type == AttentionType.ENCODER_ONLY:
            self.sliding_window = (sliding_window - 1, sliding_window - 1)
        else:
            self.sliding_window = (sliding_window - 1, 0)

        if alibi_slopes is not None:
            raise NotImplementedError("ALiBi is not supported by LPU_ATTN")
        # Soft-cap is a pre-softmax tanh on the scores, ``cap * tanh(s/cap)``.
        # The flaggems evas varlen already implements it (``softcap=``, applied
        # before the alibi/causal/window masks), so this is a pass-through, not
        # a new kernel.  ``0.0`` is the op's "disabled" sentinel.
        # ``0.0`` is the op's "disabled" sentinel, so ``None`` maps to it
        # rather than being falsy-collapsed (a value of ``0`` is not a
        # meaningful cap but must not be silently reinterpreted either).
        self.logits_soft_cap = (0.0 if logits_soft_cap is None
                               else float(logits_soft_cap))
        if is_quantized_kv_cache(kv_cache_dtype):
            raise NotImplementedError("FP8 KV cache is unsupported in LPU_ATTN")
        if sinks is not None:
            raise NotImplementedError(
                "Attention sinks are not supported by LPU_ATTN"
            )

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,  # [num_tokens, num_heads, head_size]
        key: torch.Tensor,  # [num_tokens, num_kv_heads, head_size]
        value: torch.Tensor,  # [num_tokens, num_kv_heads, head_size]
        kv_cache: torch.Tensor,  # [num_blocks, num_kv_heads, block_size, 2 * head_size]
        attn_metadata: EvasAttentionMetadata | None,
        output: torch.Tensor,  # [num_tokens, num_heads, head_size]
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "fused output quantization is not supported for LPU_ATTN"
            )

        # Warm-up path.
        if attn_metadata is None:
            return output

        num_actual_tokens = attn_metadata.num_actual_tokens

        from ...local.gems_ops import get_gems_op

        flash_attn_varlen_func = get_gems_op("flash_attn_varlen_func")

        # Use device-resident index tensors directly: EVAS Triton
        # flash_attn_varlen_func reads cu_seqlens_q, seqused_k and block_table
        # on device.
        cu_seqlens_q = _dense_lpu(attn_metadata.query_start_loc)

        # Encoder / encoder-only: no KV cache — each seq's KV is itself
        # (cu_seqlens_k == cu_seqlens_q), via a single non-paged varlen call.
        if self.attn_type in (
            AttentionType.ENCODER_ONLY,
            AttentionType.ENCODER,
        ):
            result = flash_attn_varlen_func(
                q=_dense_tokens(query, num_actual_tokens),
                k=_dense_tokens(key, num_actual_tokens),
                v=_dense_tokens(value, num_actual_tokens),
                max_seqlen_q=attn_metadata.max_query_len,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_k=attn_metadata.max_seq_len,
                cu_seqlens_k=cu_seqlens_q,
                softmax_scale=self.scale,
                causal=attn_metadata.causal,
                window_size=self.sliding_window,
                softcap=self.logits_soft_cap,
            )  # [Tq, H, D]
            output[:num_actual_tokens] = result
            return output

        # Decoder path. Expose [num_blocks, block_size, num_kv_heads, head_size]
        # K/V views for both 4-D combined and 5-D split caches.
        key_cache, value_cache = _split_kv_cache(kv_cache, self.head_size)

        if (
            self.kv_sharing_target_layer_name is None
            and key is not None
            and value is not None
        ):
            _write_flash_cache(
                key,
                value,
                key_cache,
                value_cache,
                attn_metadata.slot_mapping,
                self.kv_cache_dtype,
                layer._k_scale,
                layer._v_scale,
            )

        seq_lens = _dense_lpu(attn_metadata.seq_lens)
        block_table = _dense_lpu(attn_metadata.block_table)

        # Single paged varlen call for decode + prefill + mixed: the EVAS
        # Triton flash kernel gathers each seq's KV from the FA-layout paged
        # cache via ``block_table`` and accumulates attention in fp32.
        # ``seqused_k`` = vLLM ``seq_lens`` (decode: history; prefill: history
        # + current) — positions >= seqused_k are cut by the gather and the
        # causal mask (offset = Sk - Sq).
        result = flash_attn_varlen_func(
            q=_dense_tokens(query, num_actual_tokens),
            k=key_cache,
            v=value_cache,
            max_seqlen_q=attn_metadata.max_query_len,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_k=attn_metadata.max_seq_len,
            seqused_k=seq_lens,
            softmax_scale=self.scale,
            causal=attn_metadata.causal,
            block_table=block_table,
            window_size=self.sliding_window,
            softcap=self.logits_soft_cap,
        )  # [Tq, H, D]
        output[:num_actual_tokens] = result
        return output
