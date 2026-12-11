import torch.nn.functional as functional
import triton
import triton.language as tl

from vllm.v1.attention.backends.mla.prefill.base import MLAPrefillBackend
from vllm.v1.attention.backends.mla.triton_mla import TritonMLABackend, TritonMLAImpl


@triton.jit
def _cache_mla(
    kv,
    rope,
    cache,
    slots,
    kv_stride: tl.constexpr,
    rope_stride: tl.constexpr,
    block_stride: tl.constexpr,
    token_stride: tl.constexpr,
    block_size: tl.constexpr,
    latent_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    width: tl.constexpr,
):
    token = tl.program_id(0)
    slot = tl.load(slots + token)
    column = tl.arange(0, width)
    latent = tl.load(kv + token * kv_stride + column, column < latent_dim, other=0)
    position = tl.load(
        rope + token * rope_stride + column - latent_dim,
        (column >= latent_dim) & (column < latent_dim + rope_dim),
        other=0,
    )
    value = tl.where(column < latent_dim, latent, position)
    destination = (
        cache
        + slot // block_size * block_stride
        + slot % block_size * token_stride
        + column
    )
    tl.store(destination, value, (slot >= 0) & (column < latent_dim + rope_dim))


class IluvatarMLAImpl(TritonMLAImpl):
    def __init__(self, *args, **kwargs):
        _register_cache_gather()
        super().__init__(*args, **kwargs)

    def do_kv_cache_update(
        self, kv_c_normed, k_pe, kv_cache, slot_mapping, kv_cache_dtype, k_scale
    ):
        if kv_cache.numel() == 0:
            return
        if kv_cache_dtype not in ("auto", "float16", "bfloat16"):
            raise NotImplementedError("Iluvatar MLA requires an unquantized KV cache")
        rope = k_pe.squeeze(1)
        slots = slot_mapping.flatten()
        _cache_mla[(slots.numel(),)](
            kv_c_normed,
            rope,
            kv_cache,
            slots,
            kv_c_normed.stride(0),
            rope.stride(0),
            kv_cache.stride(0),
            kv_cache.stride(1),
            kv_cache.shape[1],
            kv_c_normed.shape[-1],
            rope.shape[-1],
            triton.next_power_of_2(kv_cache.shape[-1]),
        )


class IluvatarMLABackend(TritonMLABackend):
    supported_kv_cache_dtypes = ["auto", "float16", "bfloat16"]

    @staticmethod
    def get_name():
        return "ILUVATAR_MLA"

    @staticmethod
    def get_impl_cls():
        return IluvatarMLAImpl


class IluvatarMLAPrefillBackend(MLAPrefillBackend):
    @classmethod
    def get_name(cls):
        return "ILUVATAR_MLA_PREFILL"

    @classmethod
    def is_available(cls):
        return True

    def _attention(
        self,
        query,
        key,
        value,
        query_starts,
        key_starts,
        max_query_len,
        max_key_len,
        causal,
        return_lse,
    ):
        if return_lse:
            from .mla_prefill import attention_partial

            return attention_partial(
                query,
                key,
                value,
                query_starts,
                key_starts,
                max_query_len,
                self.scale,
                causal,
            )

        from flaggems_vllm import flash_attn_varlen_func

        padded_value = functional.pad(value, (0, query.shape[-1] - value.shape[-1]))
        result = flash_attn_varlen_func(
            query,
            key,
            padded_value,
            max_seqlen_q=max_query_len,
            cu_seqlens_q=query_starts,
            max_seqlen_k=max_key_len,
            cu_seqlens_k=key_starts,
            softmax_scale=self.scale,
            causal=causal,
            return_softmax_lse=return_lse,
        )
        return result[..., : value.shape[-1]].contiguous()

    def run_prefill_new_tokens(
        self, q, k, v, return_softmax_lse, out=None, output_scale=None
    ):
        if output_scale is not None:
            raise NotImplementedError("Quantized MLA prefill output is unsupported")
        metadata = self._prefill_metadata
        result = self._attention(
            q,
            k,
            v,
            metadata.query_start_loc,
            metadata.query_start_loc,
            metadata.max_query_len,
            metadata.max_query_len,
            True,
            return_softmax_lse,
        )
        if out is not None:
            output = result[0] if return_softmax_lse else result
            out.copy_(output)
            return (out, result[1]) if return_softmax_lse else out
        return result

    def run_prefill_context_chunk(self, chunk, q, k, v, out=None):
        output, lse = self._attention(
            q,
            k,
            v,
            chunk.query_start_loc,
            chunk.cu_seq_lens,
            chunk.max_query_len,
            chunk.max_seq_len,
            False,
            True,
        )
        if out is not None:
            out.copy_(output)
            output = out
        return output, lse


_cache_library = None


def gather_mla_cache(
    src_cache,
    dst,
    block_table,
    cu_seq_lens,
    token_to_seq,
    num_tokens,
    kv_cache_dtype,
    scale,
    seq_starts=None,
):
    if kv_cache_dtype not in ("auto", "float16", "bfloat16"):
        raise NotImplementedError("Iluvatar MLA requires an unquantized KV cache")
    import torch

    token_indices = torch.arange(num_tokens, device=src_cache.device)
    sequences = token_to_seq[:num_tokens].long()
    positions = token_indices - cu_seq_lens[sequences]
    if seq_starts is not None:
        positions = positions + seq_starts[sequences]
    block_size = src_cache.shape[1]
    blocks = block_table[sequences, positions // block_size].long()
    dst[:num_tokens].copy_(src_cache[blocks, positions % block_size])


def _register_cache_gather():
    global _cache_library
    if _cache_library is None:
        import torch

        from vllm.platforms import current_platform

        if getattr(current_platform, "vendor_name", None) != "iluvatar":
            return
        _cache_library = torch.library.Library("_C_cache_ops", "IMPL", "CUDA")
        if not torch._C._dispatch_has_kernel_for_dispatch_key(
            "_C_cache_ops::gather_and_maybe_dequant_cache", "CUDA"
        ):
            _cache_library.impl("gather_and_maybe_dequant_cache", gather_mla_cache)
