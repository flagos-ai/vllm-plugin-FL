# Copyright (c) 2026 BAAI. All rights reserved.

"""MLA KV-cache reads and writes for the T-Head PPU backend.

An empty ``VLLM_TARGET_DEVICE=empty`` build only registers schemas for
``_C_cache_ops::concat_and_cache_mla`` and
``_C_cache_ops::gather_and_maybe_dequant_cache``; there are no executable
kernels. The plugin therefore fills both gaps:

* ``concat_and_cache_mla_thead`` delegates to the public Triton writer shipped
  by the pinned FlagGems-vLLM package. The writer launches one program per
  ``slot_mapping`` entry, skips negative slots, and supports padded ``kv_c`` /
  ``k_pe`` inputs whose row count exceeds the number of active slots.
* ``gather_and_maybe_dequant_cache_thead`` gathers paged MLA context rows for
  chunked prefill (including ``seq_starts`` prefix hits and long requests).
  Its Triton kernel performs no host synchronisation and no data-dependent
  allocation. A small PyTorch implementation is kept for CPU reference tests.

The wrappers only accept the non-quantized cache dtypes supported by the
T-Head PPU path; quantized cache configurations are rejected during backend
selection before any kernel runs.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton

_CONCAT_SCHEMA = (
    "_C_cache_ops::concat_and_cache_mla("
    "Tensor kv_c, Tensor k_pe, Tensor! kv_cache, Tensor slot_mapping, "
    "str kv_cache_dtype, Tensor scale) -> ()"
)

_GATHER_SCHEMA = (
    "_C_cache_ops::gather_and_maybe_dequant_cache("
    "Tensor src_cache, Tensor! dst, Tensor block_table, Tensor cu_seq_lens, "
    "Tensor token_to_seq, int num_tokens, str kv_cache_dtype, Tensor scale, "
    "Tensor? seq_starts) -> ()"
)

_SUPPORTED_DTYPES = {
    "auto": None,
    "": None,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}

_STATE = {"library": None, "registered": False}


def _validate_dtype(kv_cache_dtype: str) -> torch.dtype | None:
    if kv_cache_dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError(
            f"THead MLA cache operations do not support cache dtype "
            f"{kv_cache_dtype!r}; use auto, fp16, or bf16"
        )
    return _SUPPORTED_DTYPES[kv_cache_dtype]


def _load_concat_and_cache_mla():
    from flaggems_vllm.ops.concat_and_cache_mla import (
        concat_and_cache_mla as flaggems_concat_and_cache_mla,
    )

    return flaggems_concat_and_cache_mla


def concat_and_cache_mla_thead(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str,
    scale: torch.Tensor,
) -> None:
    """Copy ``[kv_c, k_pe]`` rows into the paged MLA cache at active slots.

    Delegates the device kernel to the FlagGems-vLLM public writer, matching
    upstream's rule that ``slot_mapping.size(0)`` is the number of active
    tokens while ``kv_c`` / ``k_pe`` may contain extra padding rows.
    """
    expected_dtype = _validate_dtype(kv_cache_dtype)
    if kv_c.ndim != 2:
        raise ValueError("THead MLA expects kv_c [tokens, rank]")
    if k_pe.ndim == 3 and k_pe.shape[1] == 1:
        k_pe = k_pe.squeeze(1)
    elif k_pe.ndim == 1:
        if kv_c.shape[0] != 1:
            raise ValueError("THead MLA 1-D k_pe requires a single kv_c row")
        k_pe = k_pe.unsqueeze(0)
    if k_pe.ndim != 2:
        raise ValueError("THead MLA expects k_pe [tokens, rope_dim]")
    if kv_cache.ndim != 3:
        raise ValueError("THead MLA cache must be [blocks, block_size, head_size]")
    if slot_mapping.ndim != 1:
        raise ValueError("THead MLA slot_mapping must be one-dimensional")

    num_tokens = slot_mapping.numel()
    if kv_c.shape[0] < num_tokens or k_pe.shape[0] < num_tokens:
        raise ValueError(
            "THead MLA kv_c/k_pe rows must cover the slot_mapping token count"
        )
    if kv_cache.shape[2] != kv_c.shape[1] + k_pe.shape[1]:
        raise ValueError(
            "THead MLA cache head size must equal kv_lora_rank + qk_rope_head_dim"
        )
    if expected_dtype is not None and kv_cache.dtype != expected_dtype:
        raise ValueError("THead MLA cache dtype does not match kv_cache_dtype")
    if kv_c.dtype != kv_cache.dtype or k_pe.dtype != kv_cache.dtype:
        raise ValueError("THead MLA cache writes require matching dtypes")
    if num_tokens == 0:
        return

    # The FlagGems writer only distinguishes "auto" from quantized cache
    # dtypes; map the plugin's explicit non-quantized aliases back to "auto".
    writer_dtype = (
        "auto"
        if kv_cache_dtype in ("", "auto", "fp16", "float16", "bf16", "bfloat16")
        else kv_cache_dtype
    )
    try:
        writer = _load_concat_and_cache_mla()
    except ImportError as exc:
        raise RuntimeError(
            "THead MLA cache writes require flaggems-vllm's public "
            "concat_and_cache_mla implementation"
        ) from exc
    writer(kv_c, k_pe, kv_cache, slot_mapping, writer_dtype, scale)


@triton.jit
def _gather_and_maybe_dequant_cache_kernel(
    src_cache,
    dst,
    block_table,
    cu_seq_lens,
    token_to_seq,
    seq_starts,
    CACHE_BLOCK_STRIDE,
    CACHE_ENTRY_STRIDE,
    CACHE_DIM_STRIDE,
    DST_TOKEN_STRIDE,
    DST_DIM_STRIDE,
    BLOCK_TABLE_STRIDE0,
    NUM_BLOCKS,
    BLOCK_SIZE,
    HEAD_DIM,
    HAS_SEQ_STARTS: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)

    req = tl.load(token_to_seq + token).to(tl.int64)
    seq_base = tl.load(cu_seq_lens + req).to(tl.int64)
    source_token = token - seq_base
    if HAS_SEQ_STARTS:
        source_token += tl.load(seq_starts + req).to(tl.int64)

    source_valid = source_token >= 0
    logical_block = source_token // BLOCK_SIZE
    block_offset = source_token % BLOCK_SIZE
    safe_logical = tl.where(source_valid, logical_block, 0)
    safe_offset = tl.where(source_valid, block_offset, 0)
    physical_block = tl.load(block_table + req * BLOCK_TABLE_STRIDE0 + safe_logical).to(
        tl.int64
    )

    dims = tile * BLOCK_DIM + tl.arange(0, BLOCK_DIM).to(tl.int64)
    valid = (
        (dims < HEAD_DIM)
        & source_valid
        & (physical_block >= 0)
        & (physical_block < NUM_BLOCKS)
    )
    values = tl.load(
        src_cache
        + physical_block * CACHE_BLOCK_STRIDE
        + safe_offset * CACHE_ENTRY_STRIDE
        + dims * CACHE_DIM_STRIDE,
        mask=valid,
        other=0.0,
    )
    tl.store(
        dst + token * DST_TOKEN_STRIDE + dims * DST_DIM_STRIDE,
        values,
        mask=valid,
    )


def _gather_and_maybe_dequant_cache_torch(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    token_to_seq: torch.Tensor,
    num_tokens: int,
    seq_starts: torch.Tensor | None,
) -> None:
    """CPU reference matching the Triton gather semantics."""
    device = src_cache.device
    token_idx = torch.arange(num_tokens, device=device, dtype=torch.long)
    req = token_to_seq[:num_tokens].to(device=device, dtype=torch.long)
    seq_base = cu_seq_lens.to(device=device, dtype=torch.long)[req]
    source_token = token_idx - seq_base
    if seq_starts is not None:
        source_token = (
            source_token + seq_starts.to(device=device, dtype=torch.long)[req]
        )

    source_valid = source_token >= 0
    block_size = src_cache.shape[1]
    logical_block = torch.div(source_token, block_size, rounding_mode="floor")
    block_offset = source_token % block_size
    safe_logical = torch.where(
        source_valid, logical_block, torch.zeros_like(logical_block)
    )
    safe_offset = torch.where(
        source_valid, block_offset, torch.zeros_like(block_offset)
    )
    table = block_table.to(device=device, dtype=torch.long)
    physical_block = table[req, safe_logical]
    valid = source_valid & (physical_block >= 0) & (physical_block < src_cache.shape[0])
    out = torch.zeros((num_tokens, dst.shape[-1]), dtype=dst.dtype, device=dst.device)
    if valid.any():
        out[valid] = src_cache[physical_block[valid], safe_offset[valid]].to(dst.dtype)
    dst[:num_tokens].copy_(out)


def gather_and_maybe_dequant_cache_thead(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    token_to_seq: torch.Tensor,
    num_tokens: int,
    kv_cache_dtype: str,
    scale: torch.Tensor,
    seq_starts: torch.Tensor | None = None,
) -> None:
    """Gather paged MLA context rows into ``dst[:num_tokens]``.

    Mirrors upstream's ``gather_and_maybe_dequant_cache`` contract for
    non-quantized caches, including ``seq_starts`` offsets used to read from
    an existing prefix during chunked prefill.
    """
    del scale  # Unquantized cache gathers do not apply scales.
    expected_dtype = _validate_dtype(kv_cache_dtype)
    if src_cache.ndim != 3:
        raise ValueError("THead MLA src_cache must be [blocks, block_size, head_dim]")
    if dst.ndim != 2:
        raise ValueError("THead MLA gather dst must be [tokens, head_dim]")
    if block_table.ndim != 2:
        raise ValueError("THead MLA block_table must be two-dimensional")
    if cu_seq_lens.ndim != 1 or token_to_seq.ndim != 1:
        raise ValueError("THead MLA cu_seq_lens and token_to_seq must be 1-D")
    if seq_starts is not None and seq_starts.ndim != 1:
        raise ValueError("THead MLA seq_starts must be one-dimensional")
    if num_tokens < 0:
        raise ValueError("THead MLA num_tokens must be non-negative")
    if dst.shape[0] < num_tokens or token_to_seq.shape[0] < num_tokens:
        raise ValueError("THead MLA gather destination must cover num_tokens")
    if dst.shape[-1] != src_cache.shape[-1]:
        raise ValueError("THead MLA gather head size must match src_cache")
    if expected_dtype is not None and src_cache.dtype != expected_dtype:
        raise ValueError("THead MLA cache dtype does not match kv_cache_dtype")
    if src_cache.dtype != dst.dtype:
        raise ValueError("THead MLA gather requires matching cache/destination dtypes")
    if num_tokens == 0:
        return

    block_table = block_table.contiguous()
    cu_seq_lens = cu_seq_lens.contiguous()
    token_to_seq = token_to_seq.contiguous()
    if seq_starts is not None:
        seq_starts = seq_starts.contiguous()

    if src_cache.device.type == "cpu":
        _gather_and_maybe_dequant_cache_torch(
            src_cache,
            dst,
            block_table,
            cu_seq_lens,
            token_to_seq,
            num_tokens,
            seq_starts,
        )
        return

    head_dim = src_cache.shape[-1]
    block_dim = min(triton.next_power_of_2(head_dim), 1024)
    tiles = triton.cdiv(head_dim, block_dim)
    starts = seq_starts if seq_starts is not None else cu_seq_lens
    _gather_and_maybe_dequant_cache_kernel[(num_tokens, tiles)](
        src_cache,
        dst,
        block_table,
        cu_seq_lens,
        token_to_seq,
        starts,
        src_cache.stride(0),
        src_cache.stride(1),
        src_cache.stride(2),
        dst.stride(0),
        dst.stride(-1),
        block_table.stride(0),
        src_cache.shape[0],
        src_cache.shape[1],
        head_dim,
        seq_starts is not None,
        block_dim,
        num_warps=4,
    )


def _has_executable_kernel(qualified_name: str) -> bool:
    """Return whether a native/CUDA implementation exists for ``qualified_name``.

    The empty vLLM wheel registers schemas only, so checking this dispatcher
    kernel state is more accurate than probing whether ``vllm._C`` imports.
    """
    for key in (
        "CUDA",
        "CompositeImplicitAutograd",
        "CompositeExplicitAutograd",
        "CompositeExplicitAutogradNonFunctional",
    ):
        try:
            if torch._C._dispatch_has_kernel_for_dispatch_key(qualified_name, key):
                return True
        except RuntimeError:
            continue
    return False


def _op_exists(op_name: str) -> bool:
    try:
        return hasattr(torch.ops._C_cache_ops, op_name)
    except (AttributeError, RuntimeError):
        return False


def register_mla_cache_ops() -> None:
    """Bind PPU MLA cache read/write implementations where native kernels are absent."""
    if _STATE["registered"]:
        return

    library = torch.library.Library("_C_cache_ops", "FRAGMENT")
    ops = (
        ("concat_and_cache_mla", _CONCAT_SCHEMA, concat_and_cache_mla_thead),
        (
            "gather_and_maybe_dequant_cache",
            _GATHER_SCHEMA,
            gather_and_maybe_dequant_cache_thead,
        ),
    )
    for op_name, schema, impl in ops:
        qualified = f"_C_cache_ops::{op_name}"
        if _has_executable_kernel(qualified):
            continue
        if not _op_exists(op_name):
            library.define(schema)
        library.impl(op_name, impl, "CUDA")

    # Keep the Library handle alive; dropping it removes the registrations.
    _STATE["library"] = library
    _STATE["registered"] = True


def register_concat_and_cache_mla() -> None:
    """Backward-compatible entry point that registers both MLA cache ops."""
    register_mla_cache_ops()
