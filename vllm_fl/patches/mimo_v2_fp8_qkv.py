# SPDX-License-Identifier: Apache-2.0
"""Backport vLLM's FP8 QKV sharding for MiMo's four checkpoint preshards."""

from functools import wraps

import torch
from vllm.logger import init_logger

logger = init_logger("vllm.vllm_fl.patches.mimo_v2_fp8_qkv")

_CHECKPOINT_TP = 4


def _gather_tp8_qkv(
    w_full: torch.Tensor,
    s_full: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    tp_rank: int,
    block: int,
) -> torch.Tensor:
    # vLLM v0.31.0: select rank-local heads and map them to checkpoint chunks.
    tp_size = 8
    if tp_size <= num_kv_heads:
        kv_head_ids = range(
            tp_rank * (num_kv_heads // tp_size),
            (tp_rank + 1) * (num_kv_heads // tp_size),
        )
    else:
        kv_head_ids = [tp_rank // (tp_size // num_kv_heads)]
    q_head_ids = range(
        tp_rank * (num_heads // tp_size), (tp_rank + 1) * (num_heads // tp_size)
    )
    rows_per_chunk = w_full.shape[0] // _CHECKPOINT_TP
    q_heads_per_chunk = num_heads // _CHECKPOINT_TP
    kv_heads_per_chunk = num_kv_heads // _CHECKPOINT_TP
    q_per_chunk = q_heads_per_chunk * head_dim
    k_per_chunk = kv_heads_per_chunk * head_dim
    chunk_scale_rows = (rows_per_chunk + block - 1) // block
    head_rows = torch.arange(head_dim, device=w_full.device)
    v_head_rows = torch.arange(v_head_dim, device=w_full.device)
    row_index = []
    for head in q_head_ids:
        chunk, local_head = divmod(head, q_heads_per_chunk)
        row_index.append(chunk * rows_per_chunk + local_head * head_dim + head_rows)
    for head in kv_head_ids:
        chunk, local_head = divmod(head, kv_heads_per_chunk)
        row_index.append(
            chunk * rows_per_chunk + q_per_chunk + local_head * head_dim + head_rows
        )
    for head in kv_head_ids:
        chunk, local_head = divmod(head, kv_heads_per_chunk)
        row_index.append(
            chunk * rows_per_chunk
            + q_per_chunk
            + k_per_chunk
            + local_head * v_head_dim
            + v_head_rows
        )
    index = torch.cat(row_index)
    scale_index = (
        (index // rows_per_chunk) * chunk_scale_rows
        + (index % rows_per_chunk) // block
    )
    # The 0.24 Torch CPU build cannot advanced-index float8. Index its bytes
    # so this is still an exact gather of the checkpoint FP8 values.
    gathered = w_full.view(torch.uint8)[index].view(w_full.dtype)
    return gathered.float() * s_full[scale_index].repeat_interleave(block, dim=1)


def _requantize_tp8_qkv(
    grouped: torch.Tensor, block: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        GroupShape,
        scaled_quantize,
    )

    rows_rank = grouped.shape[0]
    padded = (rows_rank + block - 1) // block * block
    if padded != rows_rank:
        grouped = torch.cat(
            [grouped, grouped.new_zeros(padded - rows_rank, grouped.shape[1])], dim=0
        )
    w_rank, s_rank = scaled_quantize(
        grouped, GroupShape(block, block), dtype, compute_dtype=torch.float32
    )
    return w_rank[:rows_rank], s_rank


def apply_mimo_v2_fp8_qkv_patch() -> None:
    """Install the MiMo loader fix in the current vLLM process."""
    from vllm.model_executor.models import mimo_v2

    original = mimo_v2._shard_fp8_qkv_proj
    if getattr(original, "_fl_mimo_qkv_preshards", False):
        return

    @wraps(original)
    def shard(
        w_full: torch.Tensor,
        s_full: torch.Tensor,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        v_head_dim: int,
        tp_rank: int,
        tp_size: int,
        block: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The v0.24 helper does not take the model's checkpoint TP.
        # Match the full and sliding-window geometry of this checkpoint.
        if (
            num_heads != 64
            or num_kv_heads not in (4, 8)
            or head_dim != 192
            or v_head_dim != 128
            or w_full.shape[1] != 4096
        ):
            return original(
                w_full, s_full, num_heads, num_kv_heads, head_dim, v_head_dim,
                tp_rank, tp_size, block,
            )
        if tp_size not in (_CHECKPOINT_TP, 8):
            raise NotImplementedError(
                f"MiMo FP8 fused QKV preshard loading supports TP={_CHECKPOINT_TP} or 8, "
                f"got TP={tp_size}."
            )

        # vLLM v0.31.0, PR #57508: each checkpoint chunk already stores [Q | K | V]
        # in rank-local order, with independently tiled FP8 block scales.
        q_per_chunk = (num_heads // _CHECKPOINT_TP) * head_dim
        k_per_chunk = (num_kv_heads // _CHECKPOINT_TP) * head_dim
        v_per_chunk = (num_kv_heads // _CHECKPOINT_TP) * v_head_dim
        rows_per_chunk = q_per_chunk + k_per_chunk + v_per_chunk
        scale_rows_per_chunk = (rows_per_chunk + block - 1) // block
        expected_scale_shape = (
            _CHECKPOINT_TP * scale_rows_per_chunk,
            (w_full.shape[1] + block - 1) // block,
        )
        if (
            w_full.shape[0] != _CHECKPOINT_TP * rows_per_chunk
            or s_full.shape != expected_scale_shape
        ):
            raise ValueError(
                "MiMo FP8 fused QKV does not match the four checkpoint preshards: "
                f"weight shape={tuple(w_full.shape)}, scale shape={tuple(s_full.shape)}, "
                f"expected {_CHECKPOINT_TP * rows_per_chunk} weight rows and "
                f"scale shape={expected_scale_shape}."
            )

        if tp_size == 8:
            grouped = _gather_tp8_qkv(
                w_full, s_full, num_heads, num_kv_heads, head_dim, v_head_dim,
                tp_rank, block,
            )
            return _requantize_tp8_qkv(grouped, block, w_full.dtype)

        logger.info_once(
            "MiMo FP8 QKV loader uses checkpoint preshards "
            "(TP=%d, weight rows per shard=%d, scale rows per shard=%d).",
            tp_size,
            rows_per_chunk,
            scale_rows_per_chunk,
        )
        return (
            w_full.chunk(_CHECKPOINT_TP, dim=0)[tp_rank],
            s_full.chunk(_CHECKPOINT_TP, dim=0)[tp_rank],
        )

    shard._fl_mimo_qkv_preshards = True
    mimo_v2._shard_fp8_qkv_proj = shard
