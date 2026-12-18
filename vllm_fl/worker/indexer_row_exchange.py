# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Framework-owned zigzag row plans and integer TopK transport."""

from dataclasses import replace

import torch
import torch.distributed as dist

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["start", "rows", "chunk"])
def _pack_topk(
    source,
    packed,
    start,
    rows,
    chunk,
    STRIDE: tl.constexpr,
    RANK: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.program_id(1) * BC + tl.arange(0, BC)
    piece = tl.program_id(2)
    tile = tl.where(piece == 0, RANK, 15 - RANK)
    global_row = start + tile * chunk + row
    source_col = tl.where(col < 512, col * 4, 2048 + col - 512)
    valid = (row < chunk) & (global_row < start + rows)
    value = tl.load(
        source + global_row[:, None] * STRIDE + source_col[None, :],
        valid[:, None] & (col[None, :] < 515),
        other=-1,
    )
    tl.store(
        packed + (piece * chunk + row[:, None]) * 544 + col[None, :],
        value,
        (row[:, None] < chunk) & (col[None, :] < 544),
    )


@triton.jit(do_not_specialize=["start", "rows", "chunk"])
def _restore_topk(
    packed,
    output,
    start,
    rows,
    chunk,
    STRIDE: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.program_id(1) * BC + tl.arange(0, BC)
    tile = tl.program_id(2)
    rank = tl.where(tile < 8, tile, 15 - tile)
    piece = tl.where(tile < 8, 0, 1)
    packed_row = (2 * rank + piece) * chunk + row
    packed_col = tl.where(col < 2048, col // 4, 512 + col - 2048)
    global_row = tile * chunk + row
    valid = (
        (row[:, None] < chunk) & (global_row[:, None] < rows) & (col[None, :] < 2051)
    )
    base = tl.load(
        packed + packed_row[:, None] * 544 + packed_col[None, :], valid, other=-1
    )
    value = tl.where(
        col[None, :] < 2048, tl.where(base >= 0, base + col[None, :] % 4, -1), base
    )
    tl.store(
        output + (start + global_row[:, None]) * STRIDE + col[None, :], value, valid
    )


class ZigzagIndexerRows:
    """Split native prefill chunks into paired early/late row intervals."""

    def __init__(self, chunks, start, capacity):
        self.start = start
        self.stop = max(chunk.token_end for chunk in chunks)
        self.rows = self.stop - start
        if start < 0 or self.rows <= 0 or self.stop > capacity:
            raise ValueError("Invalid indexer query row capacity")
        cursor = start
        for chunk in chunks:
            if chunk.token_start != cursor or chunk.token_end <= cursor:
                raise ValueError("Indexer prefill chunks must cover consecutive rows")
            cursor = chunk.token_end
        self.chunk = (self.rows + 15) // 16
        cuts = [start + i * self.chunk for i in range(17)]
        self.chunks = []
        for original in chunks:
            bounds = [original.token_start]
            bounds += [x for x in cuts if original.token_start < x < original.token_end]
            bounds += [original.token_end]
            for i, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
                a, b = lo - original.token_start, hi - original.token_start
                self.chunks.append(
                    replace(
                        original,
                        token_start=lo,
                        token_end=hi,
                        cu_seqlen_ks=original.cu_seqlen_ks[a:b],
                        cu_seqlen_ke=original.cu_seqlen_ke[a:b],
                        token_to_seq=original.token_to_seq[a:b],
                        skip_kv_gather=original.skip_kv_gather or i > 0,
                    )
                )
        self.fingerprint = self.signature(self.chunks)

    @staticmethod
    def signature(chunks):
        return tuple(
            (
                id(c),
                c.token_start,
                c.token_end,
                c.skip_kv_gather,
                id(c.cu_seqlen_ks),
                id(c.cu_seqlen_ke),
            )
            for c in chunks
        )

    def narrow(self, chunk, rank):
        tile = (chunk.token_start - self.start) // self.chunk
        owner = tile if tile < 8 else 15 - tile
        if owner != rank:
            return None
        return (
            chunk.token_start,
            chunk.token_end,
            chunk.cu_seqlen_ks,
            chunk.cu_seqlen_ke,
        )


class IndexerRowExchange:
    """Exchange pool representatives and tail ids instead of dense logits."""

    def __init__(self, workspace, group, capacity):
        if group.world_size != 8 or capacity < 1:
            raise ValueError("Indexer row exchange requires TP8")
        self.group, self.capacity = group, capacity
        self.rank = group.rank_in_group
        local_rows = 2 * ((capacity + 15) // 16)
        self.local = workspace.get_persistent(
            ("indexer_row_exchange", "local", capacity),
            (local_rows, 544),
            torch.int32,
        )
        self.gathered = workspace.get_persistent(
            ("indexer_row_exchange", "gathered", capacity),
            (8 * local_rows, 544),
            torch.int32,
        )

    def warmup(self):
        self.local.fill_(-1)
        dist.all_gather_into_tensor(
            self.gathered, self.local, group=self.group.device_group
        )

    def exchange(self, buffer, plan, width):
        if (
            buffer.dtype != torch.int32
            or buffer.device != self.local.device
            or buffer.ndim != 2
            or buffer.stride(1) != 1
            or buffer.shape[1] < 2051
            or width != 2051
            or plan.stop > buffer.shape[0]
            or plan.stop > self.capacity
        ):
            raise ValueError(
                "Indexer exchange requires expanded K512 pools and K4 tail"
            )
        send = self.local[: 2 * plan.chunk]
        received = self.gathered[: 16 * plan.chunk]
        _pack_topk[(triton.cdiv(plan.chunk, 4), triton.cdiv(544, 256), 2)](
            buffer,
            send,
            plan.start,
            plan.rows,
            plan.chunk,
            buffer.stride(0),
            self.rank,
            4,
            256,
            num_warps=4,
            num_stages=1,
        )
        dist.all_gather_into_tensor(received, send, group=self.group.device_group)
        _restore_topk[(triton.cdiv(plan.chunk, 4), triton.cdiv(2051, 256), 16)](
            received,
            buffer,
            plan.start,
            plan.rows,
            plan.chunk,
            buffer.stride(0),
            4,
            256,
            num_warps=4,
            num_stages=1,
        )
