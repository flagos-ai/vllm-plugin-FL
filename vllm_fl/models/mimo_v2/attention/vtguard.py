# SPDX-License-Identifier: Apache-2.0
"""Global prefill using a stream-local, caller-owned V workspace."""
import torch

from vllm_fl.dispatch import resolve_op
from .policy64 import ensure


class VTile:
    def __init__(self, rank):
        self.pack = resolve_op("mimo_pack_v_out")
        self.fn = resolve_op("mimo_vf")
        self.cfg = dict(BLOCK_M=128, BLOCK_Q=16, num_warps=8, scenario="mla")

    def forward(self, grid, kw, ticket):
        ensure(not torch.cuda.is_current_stream_capturing(), "No VT capture")
        batch = ticket["batch"]
        n = kw["query_ptr"].shape[0]
        ensure(grid == (n // 8 + batch.n, 1), "Unsupported original grid")
        src = kw["value_cache_ptr"]
        packed = torch.empty((batch.n, 2080, 128, 32), device=src.device, dtype=src.dtype)
        self.pack(src, kw["seq_lens_ptr"], kw["block_tables_ptr"], packed)
        return self.fn((n // 16 + batch.n, 1), **dict(kw, value_cache_ptr=packed, **self.cfg))
