# Copyright (c) 2026 BAAI. All rights reserved.

"""MLA KV cache writes for the T-Head PPU backend.

``MLACommonImpl.do_kv_cache_update`` concatenates the compressed latent
(``kv_c``) with the decoupled rope key (``k_pe``) and scatters both into the
paged ``[blocks, block_size, kv_lora_rank + qk_rope_head_dim]`` cache through
``torch.ops._C_cache_ops.concat_and_cache_mla``. That kernel ships in vLLM's
native ``vllm._C`` extension, which a ``VLLM_TARGET_DEVICE=empty`` build does
not compile; the plugin only registers the schema, so the op would raise at
the first decode step.

This module supplies a Triton implementation with the same semantics. It does
no host synchronisation and no data-dependent allocation, so warmed-up
launches can be replayed from a CUDA graph with different slot contents.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton

_SCHEMA = (
    "_C_cache_ops::concat_and_cache_mla("
    "Tensor kv_c, Tensor k_pe, Tensor! kv_cache, Tensor slot_mapping, "
    "str kv_cache_dtype, Tensor scale) -> ()"
)

_SUPPORTED_DTYPES = {
    "auto": None,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}


@triton.jit
def _concat_and_cache_mla_kernel(
    kv_c,
    k_pe,
    kv_cache,
    slot_mapping,
    KV_C_TOKEN_STRIDE,
    K_PE_TOKEN_STRIDE,
    CACHE_BLOCK_STRIDE,
    CACHE_TOKEN_STRIDE,
    CACHE_DIM_STRIDE,
    SLOT_STRIDE,
    NUM_BLOCKS,
    BLOCK_SIZE,
    KV_LORA_RANK,
    QK_ROPE_DIM,
    BLOCK_ELEMENTS: tl.constexpr,
    TILES_PER_TOKEN: tl.constexpr,
):
    program = tl.program_id(0)
    token = (program // TILES_PER_TOKEN).to(tl.int64)
    tile = program % TILES_PER_TOKEN

    slot = tl.load(slot_mapping + token * SLOT_STRIDE).to(tl.int64)
    # Negative slots are graph padding; out-of-range slots would corrupt an
    # unrelated block, so both are masked instead of clamped to a real entry.
    valid_slot = (slot >= 0) & (slot < NUM_BLOCKS * BLOCK_SIZE)
    safe_slot = tl.where(valid_slot, slot, 0)
    block = safe_slot // BLOCK_SIZE
    position = safe_slot % BLOCK_SIZE

    dim = (tile * BLOCK_ELEMENTS + tl.arange(0, BLOCK_ELEMENTS)).to(tl.int64)
    total_dim = KV_LORA_RANK + QK_ROPE_DIM
    in_range = dim < total_dim
    is_latent = dim < KV_LORA_RANK

    latent = tl.load(
        kv_c + token * KV_C_TOKEN_STRIDE + dim,
        mask=valid_slot & in_range & is_latent,
        other=0.0,
    )
    rope = tl.load(
        k_pe + token * K_PE_TOKEN_STRIDE + (dim - KV_LORA_RANK),
        mask=valid_slot & in_range & (dim >= KV_LORA_RANK),
        other=0.0,
    )
    value = tl.where(is_latent, latent, rope)
    tl.store(
        kv_cache
        + block * CACHE_BLOCK_STRIDE
        + position * CACHE_TOKEN_STRIDE
        + dim * CACHE_DIM_STRIDE,
        value,
        mask=valid_slot & in_range,
    )


def concat_and_cache_mla_thead(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str,
    scale: torch.Tensor,
) -> None:
    """Copy ``[kv_c, k_pe]`` rows into the paged MLA cache at ``slot_mapping``."""
    del scale  # Unquantized cache writes do not apply scales.
    if kv_cache_dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError(
            f"THead MLA cache writes do not support cache dtype "
            f"{kv_cache_dtype!r}; use auto, fp16, or bf16"
        )
    if kv_c.ndim != 2 or k_pe.ndim not in (1, 2):
        raise ValueError("THead MLA expects kv_c [tokens, rank] and k_pe [tokens, dim]")
    if kv_cache.ndim != 3:
        raise ValueError("THead MLA cache must be [blocks, block_size, head_size]")
    if slot_mapping.ndim != 1:
        raise ValueError("THead MLA slot_mapping must be one-dimensional")
    if slot_mapping.numel() != kv_c.shape[0]:
        raise ValueError("THead MLA slot_mapping must match the kv_c token count")

    kv_c = kv_c.contiguous()
    k_pe = k_pe.reshape(k_pe.shape[0], -1).contiguous()
    num_tokens, kv_lora_rank = kv_c.shape
    qk_rope_dim = k_pe.shape[1]
    if kv_cache.shape[2] != kv_lora_rank + qk_rope_dim:
        raise ValueError(
            "THead MLA cache head size must equal kv_lora_rank + qk_rope_head_dim"
        )
    expected_dtype = _SUPPORTED_DTYPES[kv_cache_dtype]
    if expected_dtype is not None and kv_cache.dtype != expected_dtype:
        raise ValueError("THead MLA cache dtype does not match kv_cache_dtype")
    if kv_c.dtype != kv_cache.dtype or k_pe.dtype != kv_cache.dtype:
        raise ValueError("THead MLA cache writes require matching dtypes")
    if num_tokens == 0:
        return

    block_elements = 256
    tiles_per_token = triton.cdiv(kv_lora_rank + qk_rope_dim, block_elements)
    _concat_and_cache_mla_kernel[(num_tokens * tiles_per_token,)](
        kv_c,
        k_pe,
        kv_cache,
        slot_mapping,
        kv_c.stride(0),
        k_pe.stride(0),
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.stride(2),
        slot_mapping.stride(0),
        kv_cache.shape[0],
        kv_cache.shape[1],
        kv_lora_rank,
        qk_rope_dim,
        block_elements,
        tiles_per_token,
        num_warps=4,
    )


_REGISTERED = False
_LIBRARY = None


def _op_exists() -> bool:
    try:
        return hasattr(torch.ops._C_cache_ops, "concat_and_cache_mla")
    except AttributeError:
        return False


def register_concat_and_cache_mla() -> None:
    """Bind the PPU implementation when this build has no native kernel."""
    global _REGISTERED, _LIBRARY
    if _REGISTERED:
        return

    try:
        import vllm._C  # noqa: F401

        # A native build already provides the kernel; never shadow it.
        _REGISTERED = True
        return
    except (ImportError, OSError):
        pass

    library = torch.library.Library("_C_cache_ops", "FRAGMENT")
    if not _op_exists():
        library.define(_SCHEMA)
    library.impl("concat_and_cache_mla", concat_and_cache_mla_thead, "CUDA")
    # Library registrations are released when the handle is collected.
    _LIBRARY = library
    _REGISTERED = True
