# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Exchange TP-local MLA heads for query-local full heads around attention.

The runner's workspace manager owns all persistent transport storage. These
copies treat O/LSE as opaque bytes; attention arithmetic stays in its backend.
"""

import torch
import torch.distributed as dist


class MLAQueryPartition:
    def __init__(self, workspace, group, capacity):
        if group.world_size != 8 or capacity < 1:
            raise ValueError("MLA query partition requires eight ranks and capacity")
        self.group = group
        self.rank = group.rank_in_group
        self.capacity = capacity
        self.local_heads, self.dim, self.topk = 8, 512, 2176
        self.chunk_capacity = (capacity + 7) // 8
        self.padded_capacity = self.chunk_capacity * 8
        # 1024 O bytes + 4 LSE bytes; preserve 16-byte row alignment.
        self.head_bytes = 1040

        def reserve(name, shape, dtype):
            return workspace.get_persistent(
                ("mla_query_partition", name, capacity, 8, 512, 2176), shape, dtype
            )

        wire = self.padded_capacity * 8 * self.head_bytes
        self.send = reserve("send", (wire,), torch.uint8)
        self.receive = reserve("receive", (wire,), torch.uint8)
        self.query = reserve("query", (self.chunk_capacity, 64, 512), torch.bfloat16)
        self.indices = reserve("indices", (self.chunk_capacity, 2176), torch.int32)
        self.lengths = reserve("lengths", (self.chunk_capacity,), torch.int32)
        self.columns = reserve("columns", (2176,), torch.int32)
        self.columns.copy_(
            torch.arange(2176, dtype=torch.int32, device=self.columns.device)
        )

    def warmup_collectives(self):
        """Account for lazy P2P channel initialization before cache profiling."""
        self.send.zero_()
        dist.all_to_all_single(self.receive, self.send, group=self.group.device_group)

    def prepare(self, q, indices, lengths):
        tokens = q.shape[0]
        if (
            not 0 < tokens <= self.capacity
            or q.shape[1:] != (8, 512)
            or q.dtype != torch.bfloat16
            or q.device != self.send.device
            or q.stride(-1) != 1
            or indices.shape[0] != tokens
            or indices.numel() != tokens * self.topk
            or indices.dtype != torch.int32
            or indices.device != q.device
            or not indices.is_contiguous()
            or lengths is not None
            and (
                lengths.numel() != tokens
                or lengths.dtype != torch.int32
                or lengths.device != q.device
                or not lengths.is_contiguous()
            )
        ):
            raise ValueError("Invalid TP8 MLA query-partition inputs")
        chunk = (tokens + 7) // 8
        padded = chunk * 8
        size = padded * 8 * 512 * 2
        send = self.send[:size].view(torch.bfloat16).view(padded, 8, 512)
        send[:tokens].copy_(q)
        if padded > tokens:
            send[tokens:].copy_(q[-1:])
        dist.all_to_all_single(
            self.receive[:size], self.send[:size], group=self.group.device_group
        )
        query = self.query[:chunk]
        query.view(chunk, 8, 8, 512).copy_(
            self.receive[:size]
            .view(torch.bfloat16)
            .view(8, chunk, 8, 512)
            .permute(1, 0, 2, 3)
        )
        start = self.rank * chunk
        live = max(0, min(chunk, tokens - start))
        local_indices = self.indices[:chunk]
        if live:
            local_indices[:live].copy_(
                indices.view(tokens, self.topk)[start : start + live]
            )
        if live < chunk:
            local_indices[live:].copy_(indices.view(tokens, self.topk)[-1:])
        local_lengths = None
        if lengths is not None:
            local_lengths = self.lengths[:chunk]
            if live:
                local_lengths[:live].copy_(lengths.view(-1)[start : start + live])
            if live < chunk:
                local_lengths[live:].copy_(lengths.view(-1)[-1:])
            # The SDK can read a valid index beyond topk_length before its
            # final mask. Keep those integer entries invalid even for NaN KV.
            local_indices.masked_fill_(
                self.columns[None, :] >= local_lengths[:, None], -1
            )
        return query, local_indices, local_lengths

    def restore(self, output, lse, tokens, out=None):
        chunk = (tokens + 7) // 8
        if (
            output.shape != (chunk, 64, 512)
            or output.dtype != torch.bfloat16
            or lse.shape != (chunk, 64)
            or lse.dtype != torch.float32
            or output.device != self.send.device
            or lse.device != output.device
        ):
            raise ValueError("Invalid full-head MLA outputs")
        wire = self.send[: 8 * chunk * 8 * self.head_bytes].view(
            8, chunk, 8, self.head_bytes
        )
        wire[..., :1024].copy_(
            output.contiguous()
            .view(torch.uint8)
            .view(chunk, 8, 8, 1024)
            .permute(1, 0, 2, 3)
        )
        wire[..., 1024:1028].copy_(
            lse.contiguous().view(torch.uint8).view(chunk, 8, 8, 4).permute(1, 0, 2, 3)
        )
        size = wire.numel()
        dist.all_to_all_single(
            self.receive[:size], self.send[:size], group=self.group.device_group
        )
        received = self.receive[:size].view(chunk * 8, 8, self.head_bytes)
        if out is None:
            result = torch.empty(
                (tokens, 8, 512), dtype=torch.bfloat16, device=output.device
            )
        else:
            result = out[:, :8]
        result.view(torch.uint8).copy_(received[:tokens, :, :1024])
        local_lse = torch.empty((tokens, 8), dtype=torch.float32, device=output.device)
        local_lse.view(torch.uint8).view(tokens, 8, 4).copy_(
            received[:tokens, :, 1024:1028]
        )
        return result, local_lse

    def run(self, q, cache, indices, lengths, sdk, out=None):
        if out is not None:
            if (
                out.ndim != 3
                or out.shape[0] != q.shape[0]
                or out.shape[1] not in (8, 64)
                or out.shape[2] != 512
                or out.dtype != q.dtype
                or out.device != q.device
                or out.stride(-1) != 1
                or out.stride(1) < 512
                or q.shape[0] > 1
                and out.stride(0) < 7 * out.stride(1) + 512
            ):
                raise ValueError("Invalid TP8 MLA output buffer")
            if any(
                torch._C._overlaps(out, value)
                for value in (q, cache, indices, lengths)
                if value is not None
            ):
                raise ValueError("MLA output must not alias inputs")
        query, selected, counts = self.prepare(q, indices, lengths)
        output, lse = sdk(query, cache, selected, counts)
        return self.restore(output, lse, q.shape[0], out)
