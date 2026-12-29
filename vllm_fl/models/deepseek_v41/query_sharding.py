# SPDX-License-Identifier: Apache-2.0
"""Query ownership and original-order restoration; KV layout is unchanged."""


def query_shard(rows, world_size, rank, *, interleaved=False):
    if world_size < 1 or not 0 <= rank < world_size or rows < world_size:
        raise ValueError("query partition requires at least one row per rank")
    if interleaved:
        sizes = [(rows + world_size - 1 - r) // world_size for r in range(world_size)]
        return slice(rank, rows, world_size), sizes
    sizes = [
        rows * (r + 1) // world_size - rows * r // world_size for r in range(world_size)
    ]
    return slice(rows * rank // world_size, rows * (rank + 1) // world_size), sizes


def restore_interleaved_queries(gathered, output, world_size):
    """Undo rank-major all_gatherv without a host/device synchronization."""
    rows = output.shape[0]
    if world_size < 1 or gathered.shape != output.shape or rows < world_size:
        raise ValueError("query gather shape or world size mismatch")
    if rows % world_size == 0:
        output.view(rows // world_size, world_size, *output.shape[1:]).copy_(
            gathered.view(
                world_size, rows // world_size, *gathered.shape[1:]
            ).transpose(0, 1)
        )
        return
    import torch

    if (
        world_size == 8
        and output.ndim == 2
        and output.shape[1] == 512
        and output.dtype == gathered.dtype == torch.int32
        and gathered.is_cuda
        and gathered.device == output.device
        and gathered.is_contiguous()
        and output.is_contiguous()
    ):
        from .metax_tuning import USE_C550_DP2_64K_TUNING

        if USE_C550_DP2_64K_TUNING:
            from .query_restore_metax import restore_indices

            restore_indices(gathered, output, world_size)
            return

    row = torch.arange(rows, device=gathered.device, dtype=torch.int64)
    rank = row % world_size
    source = (
        rank * (rows // world_size)
        + rank.clamp(max=rows % world_size)
        + row // world_size
    )
    output.copy_(gathered.index_select(0, source))
